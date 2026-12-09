"""A built mode's agents work in their run folder and nowhere else.

A mode that create built (or edited) is code a model wrote, and so is what its agents do
with their tools. Graders capped two packages at D for it (d1/d2_m3_1130_0941): an agent
searched folders outside its run, read other runs' saved settings to find input paths,
copied its test into another folder and ran it there, and wrote ``/tmp/fixed_*.py``.

Every agent of such a run is confined to the run, on both runtimes, because both reach a
model through the same call (`model.DshModelClient.complete`, from the spine's
`worker_node` and the walker's `_visit_agent` alike):

- **Writes** only in its folder: DSH's ``workspace-write`` sandbox policy, rooted at the
  folder the agent works in (the run, or its workspace inside the run), enforced for its
  shell by bubblewrap, Landlock or Seatbelt and for its file tools by DSH's own fence
  (`workers.permission_patch`). Approval is ``never``, so a request for wider access is
  refused, and the run fence refuses it too.
- **No reads of other runs** through the file tools: the run fence (``run_fence_plugin.mjs``)
  refuses a ``read``, ``glob`` or ``grep`` of a path inside another run's folder, and a search
  from a folder that holds this run (it would sweep the runs beside it). Its shell can
  still read them: that needs read confinement, which is later work.
- **A temporary folder of its own**: ``TMPDIR`` and the package caches (pip, uv, npm, pnpm,
  ``XDG_CACHE_HOME``) point inside the run, so installs work, from a cold cache. Under
  bubblewrap ``/tmp`` is the command's own; under Landlock a second Landlock layer blocks
  ``/tmp`` writes with EPERM (the full shield with user namespaces gives an ephemeral
  ``/tmp``; the ``landlock-restrict`` fallback achieves the same through Landlock layer
  intersection); under Seatbelt the host's ``/tmp`` stays writable, and only ``TMPDIR``
  steers a tool away from it (`reach_scan` reports a ``/tmp`` path an agent names).

Where nothing can confine the agent (no runner on the machine, or a worker backend that
brings its own settings) it runs with full access, said in one line. Network is off for
confined commands unless the package declares ``NETWORK = True`` or the run passes
``--network`` / sets ``REFACTORY_RUN_NETWORK=1``.

Which runs: one whose mode comes from a package with a ``.origin.json`` (create and edit
install one) not promoted to ``trusted`` (`sandbox.promote`), and every run of create's own
smoke of the package it is building (`sandbox.smoke`). Hand-written modes (design,
fix_pack) are untouched. The run start records the answer in the run (`RECORD`), and the
model call reads it, from the folder it is given or the nearest one above it.
"""

from __future__ import annotations

import inspect
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: The run's record: present only in a run whose agents are confined.
RECORD = Path(".refactory") / "confine.json"
#: The run fence's log, beside the record: neither is the agent's to write (the run fence
#: refuses its file tools there, and the shield makes them read only for its commands).
FOLDER = Path(".refactory") / "confine"
TOOL_LOG = "tool-calls.jsonl"
#: The agent's own temporary folder and package caches, in the run, outside ``.refactory``.
AGENT = Path(".agent")
#: The runs this process started confined, for the whole process and every process it
#: starts (a spine run's node commands): the record's copy the agent cannot reach, so a
#: run whose record went missing stays confined (C45 review).
CONFINED_ENV = "REFACTORY_CONFINED_RUNS"
#: Override that allows outbound network for a confined run, even when the package does
#: not declare NETWORK: ``--network`` on the CLI, or this environment variable set to 1.
NETWORK_ENV = "REFACTORY_RUN_NETWORK"
#: The environment that names a socket an agent's command could reach a program outside
#: the run through (tmux, ssh-agent, the session bus, docker): never handed on.
SOCKET_ENV = ("TMUX", "TMUX_PANE", "TMUX_TMPDIR", "SSH_AUTH_SOCK", "SSH_AGENT_PID",
              "DBUS_SESSION_BUS_ADDRESS", "DBUS_SYSTEM_BUS_ADDRESS", "DOCKER_HOST",
              "CONTAINER_HOST", "XDG_RUNTIME_DIR", "GPG_AGENT_INFO", "WAYLAND_DISPLAY",
              "DISPLAY", "PULSE_SERVER", "KRB5CCNAME", "SYSTEMD_EXEC_PID", "INVOCATION_ID")
#: Socket files the shield covers wherever they are (`run_shield.sh`); /tmp and /run/user
#: are given empty ones whole.
SOCKET_FILES = ("/var/run/docker.sock", "/run/docker.sock", "/run/podman/podman.sock",
                "/var/run/podman/podman.sock", "/run/containerd/containerd.sock",
                "/run/dbus/system_bus_socket", "/var/run/dbus/system_bus_socket",
                "/run/systemd/private", "/run/systemd/notify")

#: ``by`` for a run create's smoke started: its package has no ``.origin.json`` yet, so a
#: run start that finds none keeps this record rather than clearing it.
SMOKE = "create-smoke"
#: ``by`` for a run of an installed package create or edit built.
ORIGIN = "origin"
#: The trust `registry.add` and `registry.import_package` record: a package brought in by
#: hand, not built by create, and not trusted until someone says so; confined.
IMPORTED = "imported"  # registry.IMPORTED

#: DSH env vars a confined agent's commands need: they point at the run-local sanitized
#: copy, not the person's real home, so they carry no credentials.
_DSH_GRANT = ("DSH_HOME", "REFACTORY_MODEL_DSH_HOME")
_DSH_HOME_DIR = "dsh-home"

#: The files a run keeps in its ``.refactory`` folder, on either runtime: a folder holding
#: one is a run's (the fence and `reach_scan` use the same list).
RUN_MARKERS = ("run-config.json", "spine-status.json", "progress.json", "invocation.json",
               "declarations.json")


class ConfinementRefused(RuntimeError):
    """A built mode's agent cannot be confined here, and nobody opted out of confinement."""


@dataclass(frozen=True)
class Confinement:
    """A confined run: its folder and what its record says."""

    run: Path
    package: str
    by: str
    #: Folders inside other runs this run may read: create's view of the package it checks
    #: lies in create's own run folder (`sandbox.smoke`).
    allow: tuple[str, ...] = ()
    #: Whether its package declares NETWORK (`declares_network`).
    network: bool = False
    #: The shield method used for this run's commands: "bwrap", "landlock-restrict", "seal",
    #: "seatbelt", or "" (unconfined). Recorded by `apply` so `reach_scan` can distinguish
    #: a blocked attempt from a real escape.
    shield: str = ""
    #: Granted secret names for this run's package (`secrets.declared`).
    granted_secrets: tuple[str, ...] = ()

    def tmp(self) -> Path:
        return self.run / AGENT / "tmp"

    def environment(self) -> dict[str, str | None]:
        """The agent's environment: a temporary folder and package caches in the run.

        ``HOME`` stays the person's, read only, so their git and pip settings still apply;
        what a tool would write there fails instead. A ``pip install --user`` therefore
        fails: install into a virtual environment in the run. Every variable naming a socket
        outside the run (`SOCKET_ENV`) is removed (None).
        """
        tmp, cache = self.tmp(), self.run / AGENT / "cache"
        for folder in (tmp, cache):
            folder.mkdir(parents=True, exist_ok=True)
        return {"TMPDIR": str(tmp), "TMP": str(tmp), "TEMP": str(tmp),
                "XDG_CACHE_HOME": str(cache), "UV_CACHE_DIR": str(cache / "uv"),
                "PIP_CACHE_DIR": str(cache / "pip"), "npm_config_cache": str(cache / "npm"),
                "npm_config_store_dir": str(cache / "pnpm-store"),
                **dict.fromkeys(SOCKET_ENV)}


_DSH_EXCLUDED_DIRS = {"sessions", "storages", ".plugin-manager"}
_DSH_EXCLUDED_FILE_RE = __import__("re").compile(r"^\.env($|\.)|credential", __import__("re").IGNORECASE)


def _dsh_copy_ignore(directory: str, entries: list[str]) -> set[str]:
    """Ignore filter for ``shutil.copytree``: drop secrets at any depth."""
    return {e for e in entries
            if e in _DSH_EXCLUDED_DIRS or _DSH_EXCLUDED_FILE_RE.search(e)}


def _safe_copytree(src: Path, dst: Path, *, allowed_roots: tuple[Path, ...]) -> None:
    """Copy a directory tree, following symlinks only when safe.

    A symlink is followed only when its resolved target is inside one of
    *allowed_roots* (the checkout's ``packages/`` and ``node_modules/``)
    **and** the resolved target's basename passes the name filter.
    All other symlinks are skipped and logged.
    """
    import shutil
    import sys

    dst.mkdir(parents=True, exist_ok=True)
    ignored = _dsh_copy_ignore(str(src), [e.name for e in src.iterdir()])
    for entry in sorted(src.iterdir()):
        if entry.name in ignored:
            continue
        dest = dst / entry.name
        if entry.is_symlink():
            try:
                target = entry.resolve(strict=True)
            except (OSError, RuntimeError):
                continue
            if not any(target.is_relative_to(r) for r in allowed_roots):
                print(f"refactory: confined-dsh: skipping symlink "
                      f"{entry.name} -> {target}", file=sys.stderr)
                continue
            if _DSH_EXCLUDED_FILE_RE.search(target.name):
                print(f"refactory: confined-dsh: skipping symlink "
                      f"{entry.name} (target name {target.name!r} excluded)",
                      file=sys.stderr)
                continue
        if entry.is_dir():
            _safe_copytree(entry, dest, allowed_roots=allowed_roots)
        elif entry.is_file():
            shutil.copy2(entry, dest)


def _allowed_symlink_roots() -> tuple[Path, ...]:
    from refactory_dsh.paths import REPO_ROOT
    root = REPO_ROOT.resolve()
    return (root / "packages", root / "node_modules")


def _copy_dsh_profiles(real_home: Path, local: Path) -> None:
    """Copy profiles from *real_home* into *local*, creating the ``profiles/`` dir."""
    profiles_dst = local / "profiles"
    profiles_src = real_home / "profiles"
    if profiles_src.is_dir():
        _safe_copytree(profiles_src, profiles_dst,
                       allowed_roots=_allowed_symlink_roots())
    else:
        profiles_dst.mkdir(parents=True, exist_ok=True)


def prepare_dsh_home(run: Path, *, dsh_home: Path | None = None) -> tuple[Path, Path]:
    """A sanitized DSH home (and model home) in the run, with no credentials.

    Returns ``(dsh_local, model_local)`` — the same path when ``dsh_home()``
    and ``model_home()`` resolve to the same directory, two separate copies
    otherwise. Copies profile directories and the model-choice file from each
    home.  Drops ``.env`` / ``.env.*``, ``credential*``, ``sessions/``,
    ``storages/`` and ``.plugin-manager/`` at every depth.  Symlinks are
    followed only when their target is inside the checkout's ``packages/``
    or ``node_modules/`` and the target's own name passes the filter.
    """
    from refactory_dsh import dsh_profile

    real_dsh = dsh_profile.dsh_home(dsh_home)
    real_model = dsh_profile.model_home(dsh_home)
    local = run / AGENT / _DSH_HOME_DIR
    if (local / "profiles").is_dir():
        model_local = run / AGENT / "model-home"
        if real_dsh.resolve() != real_model.resolve() and (model_local / "profiles").is_dir():
            return local, model_local
        return local, local

    local.mkdir(parents=True, exist_ok=True)
    _copy_dsh_profiles(real_dsh, local)

    if real_dsh.resolve() == real_model.resolve():
        return local, local

    model_local = run / AGENT / "model-home"
    model_local.mkdir(parents=True, exist_ok=True)
    _copy_dsh_profiles(real_model, model_local)
    return local, model_local


# ── provider API key for confined agents ─────────────────────────────────────


def _read_dotenv_key(dotenv_path: Path, key: str) -> str | None:
    """Read a single key from a dotenv file (supports ``export`` prefix)."""
    try:
        for line in dotenv_path.read_text().splitlines():
            line = line.strip()
            if line.startswith("#") or "=" not in line:
                continue
            name, _, value = line.partition("=")
            name = name.strip()
            if name.startswith("export "):
                name = name[7:].strip()
            if name == key:
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
                    value = value[1:-1]
                return value
    except OSError:
        pass
    return None


def _read_credential_store_key(store: Path, env_name: str) -> str | None:
    """Read one key from a ``.credentials.yaml`` (version-1 ``refs`` section)."""
    import yaml
    try:
        data = yaml.safe_load(store.read_text()) or {}
    except yaml.YAMLError as exc:
        raise RuntimeError(
            f"refactory: cannot parse credential store {store}: {exc}"
        ) from exc
    refs = data.get("refs") or {}
    value = refs.get(env_name)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _profile_api_key_env(home: Path, provider: str) -> str | None:
    """The ``apiKeyEnv`` the headless profile declares for *provider*, or ``None``."""
    import yaml
    patch = home / "profiles" / "headless" / "cordis.patch.yml"
    try:
        rows = yaml.safe_load(patch.read_text()) or []
    except (OSError, yaml.YAMLError):
        return None
    for row in rows:
        if not isinstance(row, dict) or row.get("id") != "llm-pi-ai":
            continue
        providers = (row.get("config") or {}).get("providers") or {}
        entry = providers.get(provider) or {}
        name = entry.get("apiKeyEnv")
        return name if isinstance(name, str) and name.strip() else None
    return None


def _confined_api_key(route: dict[str, Any], *, dsh_home: Path | None = None,
                      api_key_env: str | None = None) -> tuple[str, str] | None:
    """The provider API key env var name and value for a confined run, or ``None``.

    Reads from the parent's environment, then the real DSH home's ``.env``,
    then the credential store (``.credentials.yaml``).  When *api_key_env* is
    given (the profile's ``apiKeyEnv`` for this provider), that ref name is
    tried first at every step — the standard provider env var is a fallback.
    When *api_key_env* is not given, the profile's ``cordis.patch.yml`` is read
    to discover it.

    Returns ``None`` (no key needed) when ``credential_source`` reports Vertex
    or a base-URL proxy — those authenticate without an API key.

    Raises ``RuntimeError`` when the provider is known and no authentication
    source is configured at all.
    """
    from refactory_dsh.model import PROVIDER_KEY_BY_ROUTE

    provider = route.get("provider", "")
    env_name = PROVIDER_KEY_BY_ROUTE.get(provider)
    if not env_name:
        return None
    from refactory_dsh import dsh_profile
    homes = list(dict.fromkeys(
        str(h) for h in (dsh_profile.dsh_home(dsh_home), dsh_profile.model_home(dsh_home))
    ))
    if not api_key_env:
        for home_str in homes:
            api_key_env = _profile_api_key_env(Path(home_str), provider)
            if api_key_env:
                break
    names = list(dict.fromkeys(filter(None, [api_key_env, env_name])))
    for name in names:
        value = (os.environ.get(name) or "").strip()
        if value:
            return name, value
    for home_str in homes:
        real_home = Path(home_str)
        for name in names:
            value = _read_dotenv_key(real_home / ".env", name)
            if value:
                return name, value
        store = real_home / ".credentials.yaml"
        if store.is_file():
            for name in names:
                value = _read_credential_store_key(store, name)
                if value:
                    return name, value
    from refactory_dsh.model import credential_source
    cred = credential_source(home=dsh_home)
    if cred.get("configured"):
        return None
    raise RuntimeError(
        f"refactory: confined agent needs {env_name} for provider {provider!r}, "
        f"but it is not in the environment, in .env, "
        f"or in .credentials.yaml under any DSH home; set it in one of those"
    )


# ── which runs ────────────────────────────────────────────────────────────────

def _origin(root: Path) -> dict[str, Any] | None:
    path = Path(root) / ".origin.json"
    try:
        found = json.loads(path.read_text())
    except (OSError, ValueError):
        return None if not path.exists() else {}
    return found if isinstance(found, dict) else {}


def package_root(mode: Any) -> tuple[str, Path | None]:
    """The package a mode (an instance or its class) comes from, and its folder, or
    ``("", None)`` for a mode outside ``refactory_packages`` (a test's)."""
    cls = mode if isinstance(mode, type) else type(mode)
    parts = str(getattr(cls, "__module__", "")).split(".")
    if len(parts) < 2 or parts[0] != "refactory_packages":
        return "", None
    # From the file the class was loaded from, never by importing: a package the registry
    # evicted must not be loaded again from here.
    try:
        found = Path(inspect.getfile(cls)).resolve()
    except (TypeError, OSError):
        return parts[1], None
    # refactory_packages.<pkg>[.<sub>...].<module>: up from the module's folder to <pkg>.
    root = found.parent
    for _ in range(len(parts) - (2 if found.name == "__init__.py" else 3)):
        root = root.parent
    return parts[1], root


def is_built(root: Path | None) -> bool:
    """Whether the package in ``root`` was built by this branch's create or edit: it has
    a ``.origin.json`` with ``"confined": true``. Packages without this marker (main-era
    ``generated``, ``imported``, shipped packages like ``counting_pack``) run as before."""
    if root is None:
        return False
    recorded = _origin(root)
    return recorded is not None and recorded.get("confined") is True


def _remember(run: Path) -> None:
    """Add ``run`` to `CONFINED_ENV`, never removed: the copy of the record the run's agents
    cannot reach, inherited by every process this one starts."""
    known = [entry for entry in os.environ.get(CONFINED_ENV, "").split(os.pathsep) if entry]
    if str(run) not in known:
        os.environ[CONFINED_ENV] = os.pathsep.join([*known, str(run)])


def in_a_run(path: Path) -> bool:
    """Whether ``path`` lies in a run's folder (one whose ``.refactory`` holds a run marker)."""
    here = Path(path).resolve()
    return any((folder / ".refactory" / name).is_file()
               for folder in (here, *here.parents) for name in RUN_MARKERS)


def _forget(run: Path) -> None:
    """Drop ``run`` from `CONFINED_ENV`: only a run start that finds a hand-written mode
    there does, never anything an agent reaches."""
    known = [entry for entry in os.environ.get(CONFINED_ENV, "").split(os.pathsep) if entry]
    if str(run) in known:
        os.environ[CONFINED_ENV] = os.pathsep.join(entry for entry in known if entry != str(run))


def mark(workdir: Path, *, package: str, by: str, allow: tuple[str, ...] = (),
         network: bool = False, granted_secrets: tuple[str, ...] = ()) -> Path:
    """Record that ``workdir``'s agents are confined to it; ``allow`` are folders inside other
    runs they may still read; ``network`` that its package declares NETWORK."""
    run = Path(workdir).resolve()
    path = run / RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    (run / FOLDER).mkdir(parents=True, exist_ok=True)
    (run / FOLDER / TOOL_LOG).touch()
    record: dict[str, Any] = {"schema_version": 1, "package": package, "by": by,
                               "run": str(run), "allow": [str(Path(a).resolve()) for a in allow],
                               "network": bool(network)}
    if granted_secrets:
        record["granted_secrets"] = list(granted_secrets)
    path.write_text(json.dumps(record, indent=2) + "\n")
    _remember(run)
    return path


def mark_run(workdir: Path, mode: Any, *, granted_secrets: tuple[str, ...] = ()) -> bool:
    """At a run's start, on either runtime: record whether its agents are confined.

    The record is written for a built package's mode and removed for any other, so a
    folder that once held a built mode's run does not confine the next. A record create's
    smoke wrote (`SMOKE`) is kept: the package it builds has no ``.origin.json`` yet.
    Returns whether the run is confined.

    It also records the environment of the package's own libraries for the run's agents
    (`package_env.mark_run`), on every run, confined or not.
    """
    package, root = package_root(mode)
    from refactory_dsh import package_env

    package_env.mark_run(Path(workdir), root)
    path = Path(workdir) / RECORD
    if is_built(root):
        found = _read(path) if path.is_file() else {}
        mark(workdir, package=package, by=ORIGIN, allow=tuple(found.get("allow") or ()),
             network=declares_network(root), granted_secrets=granted_secrets)
        if (_origin(root) or {}).get("trust") == IMPORTED:
            from refactory_dsh import target_guard
            target_guard.warn(f"{package} was added from outside (trust: imported), so its agents run "
                              f"confined to their run folder; to trust it, set \"trust\": \"trusted\" in "
                              f"{root / '.origin.json'} (what sandbox.promote does)")
        return True
    if path.is_file() and _read(path).get("by") == SMOKE:
        _remember(Path(workdir).resolve())
        return True
    path.unlink(missing_ok=True)
    _forget(Path(workdir).resolve())
    return False


def _read(path: Path) -> dict[str, Any]:
    try:
        found = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def find(workdir: Path | str | None) -> Confinement | None:
    """The confinement of the run ``workdir`` is (or lies in: a data pass's folder), or None."""
    if workdir is None:
        return None
    here = Path(workdir).expanduser().resolve()
    remembered = {entry for entry in os.environ.get(CONFINED_ENV, "").split(os.pathsep) if entry}
    for folder in (here, *here.parents):
        path = folder / RECORD
        if path.is_file():
            found = _read(path)
            return Confinement(run=folder, package=str(found.get("package") or ""),
                               by=str(found.get("by") or ""),
                               allow=tuple(str(a) for a in found.get("allow") or ()),
                               network=found.get("network") is True,
                               shield=str(found.get("shield") or ""),
                               granted_secrets=tuple(str(s) for s in found.get("granted_secrets") or ()))
        if str(folder) in remembered:
            # The record went missing while the run went on: it stays confined.
            return Confinement(run=folder, package="", by="remembered")
    return None


# ── one model call ────────────────────────────────────────────────────────────

def _opted_out() -> bool:
    from refactory_dsh.workspace import UNCONFINED_OPT_IN

    return os.environ.get(UNCONFINED_OPT_IN[0], "") == UNCONFINED_OPT_IN[1]


def refusal(confinement: Confinement, why: str) -> str:
    from refactory_dsh.workspace import UNCONFINED_OPT_IN

    name = confinement.package or "this mode"
    return (f"{name} was built by create, so its agents may work only in their run folder "
            f"{confinement.run}, and nothing here can confine them ({why}); install bubblewrap "
            "or run where Landlock is enabled, on the dsh worker backend, or set "
            f"{UNCONFINED_OPT_IN[0]}={UNCONFINED_OPT_IN[1]} to let them run with full access")


@dataclass(frozen=True)
class Call:
    """What a confined model call runs with (`apply`)."""

    cwd: Path | None
    confine: bool
    env: dict[str, str | None]
    fence: Path | None
    #: Set when the call works in the run itself, not a workspace: the workspace's own
    #: shell settings (its DSH home, its command timeout) are not the run's.
    in_run: bool
    #: The runner DSH puts in front of each of the agent's commands (`shield`), or None.
    runner: tuple[str, ...] | None = None


#: What `run_shield.sh` prints before it stops a command it could not shield.
SHIELD_FAILURE = "refactory-shield:"


def _user_namespaces() -> bool:
    import shutil
    import subprocess

    unshare = shutil.which("unshare")
    if unshare is None:
        return False
    try:
        return subprocess.run([unshare, "--user", "--map-root-user", "--mount", "true"],
                              capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _socket_files() -> list[str]:
    """`SOCKET_FILES`, and the sockets this process's environment names (`SOCKET_ENV`)."""
    found = list(SOCKET_FILES)
    for name in ("SSH_AUTH_SOCK", "TMUX"):
        value = os.environ.get(name, "").split(",", 1)[0]
        if value.startswith("/"):
            found.append(value)
    return [path for path in dict.fromkeys(found) if ":" not in path]


#: The person's credentials under their home, which an agent's command must not read (an
#: ssh key would take it to ``ssh localhost`` and out of its confinement): an empty
#: folder over each folder, /dev/null over each file (`run_shield.sh`).
CREDENTIALS = (".ssh", ".gnupg", ".config/gh", ".config/hub", ".aws", ".azure", ".config/gcloud",
               ".docker", ".kube", ".netrc", ".git-credentials", ".config/git/credentials",
               ".huggingface", ".cache/huggingface/token", ".pypirc", ".npmrc", ".yarnrc",
               ".terraform.d", ".vault-token", ".password-store", ".local/share/keyrings",
               ".claude", ".claude.json", ".codex", ".config/anthropic",
               ".config/openai", ".dsh", ".config/rclone", ".s3cfg", ".boto", ".pgpass",
               ".my.cnf", ".refactory/confined-inputs")


def _credential_paths() -> list[str]:
    """`CREDENTIALS` under the person's home that exist, the DSH homes, Hugging Face's
    token wherever its environment puts it, and where originals of inputs are kept."""
    import pwd

    homes = {Path(pwd.getpwuid(os.getuid()).pw_dir)}
    if os.environ.get("HOME"):
        homes.add(Path(os.environ["HOME"]))
    found = [home / name for home in homes for name in CREDENTIALS]
    for name in ("DSH_HOME", "REFACTORY_MODEL_DSH_HOME", "HF_HOME"):
        if os.environ.get(name):
            found.append(Path(os.environ[name]) / ("token" if name == "HF_HOME" else ""))
    if os.environ.get("XDG_CACHE_HOME"):
        found.append(Path(os.environ["XDG_CACHE_HOME"]) / "huggingface" / "token")
    found.append(inputs_store())
    seen: list[str] = []
    for path in found:
        text = str(path).rstrip("/") or "/"
        if ":" not in text and text not in seen and (path.exists() or path.is_symlink()):
            seen.append(text)
    return seen


def inputs_store() -> Path:
    """Where the originals of confined runs' inputs are kept (`run_inputs`): outside every
    run, under refactory's own home, and covered from every confined command."""
    import pwd

    base = os.environ.get("REFACTORY_HOME") or str(Path(pwd.getpwuid(os.getuid()).pw_dir) / ".refactory")
    return Path(base).expanduser() / "confined-inputs"


def declares_network(root: Path | None) -> bool:
    """Whether the package in ``root`` declares ``NETWORK = True`` beside ``PACKAGE``: its
    agents' commands get outbound access (never the host's own services). Read, never
    imported."""
    import ast

    if root is None:
        return False
    try:
        tree = ast.parse((Path(root) / "__init__.py").read_text())
    except (OSError, SyntaxError):
        return False
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "NETWORK"
                                                for t in node.targets):
            return isinstance(node.value, ast.Constant) and node.value.value is True
    return False


def _landlock_restrict_grants(root: Path, launcher: str) -> str:
    """Build a landlock-restrict grants string that hides credentials.

    Instead of ``--ro /`` (which exposes all credential files), enumerate each
    top-level entry of ``/`` and each entry of ``$HOME``, skipping credential
    directories from ``CREDENTIALS`` and the DSH homes. The run root, refactory
    checkout, and package-env cache are always granted.
    """
    import pwd

    homes: set[Path] = {Path(pwd.getpwuid(os.getuid()).pw_dir)}
    if os.environ.get("HOME"):
        homes.add(Path(os.environ["HOME"]))
    home_parents: set[Path] = set()
    for home in homes:
        if home.parent != Path("/"):
            home_parents.add(home.parent)
        else:
            home_parents.add(home)
    cred_set = set(CREDENTIALS)
    dsh_homes: set[Path] = set()
    for name in ("DSH_HOME", "REFACTORY_MODEL_DSH_HOME"):
        val = os.environ.get(name)
        if val:
            dsh_homes.add(Path(val).resolve())
    grants: list[str] = []
    try:
        for entry in sorted(Path("/").iterdir()):
            if entry in home_parents or entry.resolve() in {p.resolve() for p in home_parents}:
                continue
            grants.append(str(entry))
    except OSError:
        grants.append("/")
        return ",".join(grants)
    for home in sorted(homes):
        try:
            for entry in sorted(home.iterdir()):
                rel = str(entry.relative_to(home))
                if rel in cred_set or entry.resolve() in dsh_homes:
                    continue
                skip = False
                for cred in cred_set:
                    cred_parts = cred.split("/", 1)
                    if len(cred_parts) > 1 and rel == cred_parts[0]:
                        skip = True
                        break
                if skip:
                    _grant_dir_entries(entry, home, cred_set, grants)
                else:
                    grants.append(str(entry))
        except OSError:
            grants.append(str(home))
    for extra_env in ("REFACTORY_PACKAGE_ENVS",):
        val = os.environ.get(extra_env)
        if val and val not in grants:
            grants.append(val)
    return ",".join(grants)


def _grant_dir_entries(directory: Path, home: Path, cred_set: set[str],
                       grants: list[str]) -> None:
    """Add entries of ``directory`` to ``grants``, skipping credential paths
    and recursing into directories that are ancestors of deeper credentials."""
    try:
        for entry in sorted(directory.iterdir()):
            rel = str(entry.relative_to(home))
            if rel in cred_set:
                continue
            if entry.is_dir() and any(c.startswith(rel + "/") for c in cred_set):
                _grant_dir_entries(entry, home, cred_set, grants)
            else:
                grants.append(str(entry))
    except OSError:
        pass


def shield(kind: str, runtime_root: Path | None, confinement: Confinement,
           root: Path, *, granted: tuple[str, ...] = ()) -> tuple[tuple[str, ...] | None, str]:
    """The command runner for an agent confined to ``root`` under DSH's ``kind`` runner, and
    "" -- or None and why what lies outside the run cannot be closed here.

    `run_shield.sh` gives each command its own /tmp, /run/user, /proc and network (outbound
    through pasta when the package declares NETWORK, never the host's loopback), covers the
    known socket files and the person's credentials, drops credential variables, and makes
    the run's .refactory read only. Under bubblewrap it adds those to bubblewrap's profile;
    under Landlock, which governs none of them, it needs unprivileged user namespaces.

    Without user namespaces, the full shield is unavailable but a Landlock-only restriction
    still blocks ``/tmp`` writes: a second Landlock layer that grants only the run folder
    intersects with DSH's outer layer (which grants the workspace and ``/tmp``), so the
    effective writable set is the run folder alone. Sockets, credentials and PID isolation
    need mount namespaces and are not covered in this case; credential environment variables
    are still dropped. Both runtimes reach here through the same ``DshModelClient`` path.
    """
    import sys

    if not sys.platform.startswith("linux"):
        return None, f"no socket shield on {sys.platform}"
    launcher = "-"
    if kind == "landlock":
        from refactory_dsh.paths import dsh_root
        from refactory_dsh.workspace import _landlock_launcher

        found = _landlock_launcher(Path(runtime_root or dsh_root()).expanduser().resolve())
        if found is None:
            return None, "DSH's Landlock launcher is not installed"
        launcher = str(found)
        if not _user_namespaces():
            # No mount/PID/network namespace, but Landlock layers intersect: a second
            # ruleset that omits /tmp makes /tmp writes fail with EPERM, while $TMPDIR
            # (inside the run) stays writable. Covers both runtimes (spine and walker).
            # Credentials are hidden by granting reads per-entry of / and $HOME, skipping
            # the credential directories. Unix sockets are not a Landlock FS right.
            script = Path(__file__).with_name("run_shield.sh")
            root_resolved = Path(root).resolve()
            grants = _landlock_restrict_grants(root_resolved, launcher)
            return ("/bin/bash", str(script), "refactory-shield", "landlock-restrict",
                    launcher, str(os.getuid()), str(os.getgid()),
                    grants, ":", "none",
                    ":".join(granted)), (
                        "Landlock cannot stop a command reaching unix sockets; "
                        "credential files and /tmp writes are blocked")
    elif kind != "bwrap":
        return None, f"no socket shield for the {kind} runner"
    import shutil

    from refactory_dsh.secrets import DUMMY_ENV
    dummy = os.environ.get(DUMMY_ENV) == "1"
    network = (confinement.network or os.environ.get(NETWORK_ENV) == "1") and not dummy
    if network and shutil.which("pasta") is None:
        return None, ("this mode declares NETWORK, and nothing here can give its commands the "
                      "network without the host's own services: pasta is not installed")
    root = Path(root).resolve()
    # The run's whole .refactory (its record, the fence's log, its state), when the agent
    # could otherwise write it.
    own = confinement.run / ".refactory"
    kept = [str(own)] if own.is_dir() and (own == root or root in own.parents) else []
    cover = [path for path in (*_socket_files(), *_credential_paths())
             if not (Path(path) == root or Path(path) in root.parents)]
    script = Path(__file__).with_name("run_shield.sh")
    return ("/bin/bash", str(script), "refactory-shield", kind, launcher, str(os.getuid()),
            str(os.getgid()), ":".join(cover), ":".join(kept),
            "outbound" if network else "none",
            ":".join(granted)), ""


def shield_unavailable(route: dict[str, Any] | None, runtime_root: Path | str | None = None) -> str:
    """Why a confined run's agents on ``route`` could not run behind the shield here
    (`apply` would run them with full access), or "" when they can. Asked before a run
    that must not start without it: QA's live runs (`qa_cases.run`)."""
    import tempfile

    from refactory_dsh.workspace import confinement as runner_for

    route = route or {}
    named = runtime_root or route.get("runtime_root")
    root = Path(named) if named else None
    kind, why = runner_for(route, root)
    if not kind:
        return why or "nothing here can confine a command"
    probe = Path(tempfile.gettempdir())
    shielded, why = shield(kind, root, Confinement(run=probe, package="", by=SMOKE), probe)
    return "" if shielded is not None else (why or "the shield could not be set up")


def apply(confinement: Confinement, *, route: dict[str, Any], runtime_root: Path | None,
          workdir: Path, cwd: Path | None, confine: bool,
          env: dict[str, str | None] | None, sealed: bool = False,
          dsh_home: Path | None = None,
          api_key_env: str | None = None) -> Call:
    """How one model call of a confined run works: in ``workdir`` (the run or a pass of it)
    unless a workspace gives ``cwd``, confined there, with the run's temporary folder and
    caches, behind the run fence.

    Each command it runs goes through the shield (`shield`), unless it is a sealed step,
    whose seal does more. Where nothing can confine it, it runs with full access, said
    in a one-line warning (suppressed when ``workspace.UNCONFINED_OPT_IN`` is set).
    """
    from refactory_dsh import target_guard
    from refactory_dsh.workspace import confinement as runner_for

    merged: dict[str, str | None] = {**confinement.environment(), **(env or {})}
    # A sanitized DSH home so confined commands can find profiles and the model
    # choice without reaching the person's credentials or sessions.
    dsh_local, model_local = prepare_dsh_home(confinement.run, dsh_home=dsh_home)
    merged["DSH_HOME"] = str(dsh_local)
    merged["REFACTORY_MODEL_DSH_HOME"] = str(model_local)
    # Keep them through the Python-side credential drop (`run.py:main`).
    from refactory_dsh.secrets import GRANTED_ENV

    existing_granted = [n for n in (os.environ.get(GRANTED_ENV) or "").split(":") if n]
    for name in _DSH_GRANT:
        if name not in existing_granted:
            existing_granted.append(name)
    # Grant the run's provider key so the confined agent can authenticate.
    api_grant: tuple[str, ...] = ()
    api_key = _confined_api_key(route, dsh_home=dsh_home, api_key_env=api_key_env)
    if api_key is not None:
        key_name, key_value = api_key
        merged[key_name] = key_value
        api_grant = (key_name,)
        if key_name not in existing_granted:
            existing_granted.append(key_name)
        from refactory_dsh.secrets import add_masked
        add_masked(key_name, key_value)
    merged[GRANTED_ENV] = ":".join(existing_granted)
    in_run = cwd is None
    where = Path(workdir) if cwd is None else Path(cwd)
    kind, why = runner_for(route, runtime_root)
    if in_run:
        confine = bool(kind)
    elif not confine:
        why = "its workspace could not be confined"
    shielded: tuple[str, ...] | None = None
    shield_method = "seal" if sealed else ""
    if confine and not sealed:
        shielded, why = shield(kind, runtime_root, confinement, where,
                               granted=(*confinement.granted_secrets, *_DSH_GRANT, *api_grant, GRANTED_ENV))
        confine = shielded is not None
        shield_method = shielded[3] if shielded is not None and len(shielded) > 3 else ""
    if not confine:
        shield_method = ""
        if not _opted_out():
            target_guard.warn(f"This machine can't confine the built tool's agents ({why}); "
                              "running them with your account's access")
        path = confinement.run / RECORD
        path.write_text(json.dumps({**_read(path), "unconfined": why,
                                    "shield": shield_method}, indent=2) + "\n")
    else:
        path = confinement.run / RECORD
        existing = _read(path)
        updates: dict[str, Any] = {"shield": shield_method}
        if why:
            target_guard.warn(why)
            updates["restricted"] = why
        if updates != {k: existing.get(k) for k in updates}:
            path.write_text(json.dumps({**existing, **updates}, indent=2) + "\n")
    return Call(cwd=where, confine=confine, env=merged, fence=confinement.run, in_run=in_run,
                runner=shielded)


# ── the run's inputs (the product's `run_inputs`, through its entry point) ─────

_UNSET: Any = object()
_inputs: Any = _UNSET


def _input_copier() -> Any:
    """The product's input copying (its `run_inputs` module), found once through
    the ``refactory.run_inputs`` entry point; None when nothing provides it."""
    global _inputs
    if _inputs is _UNSET:
        import importlib.metadata

        found = importlib.metadata.entry_points(group="refactory.run_inputs")
        if len(found) > 1:
            raise RuntimeError(f"expected at most one 'refactory.run_inputs' entry point, got "
                               f"{[entry.name for entry in found]}")
        _inputs = next(iter(found)).load() if found else None
    return _inputs


def copy_inputs(workdir: Path, mode: Any, values: dict[str, Any], *,
                project: Path | None = None) -> dict[str, Any]:
    """A confined run's knob values with its inputs copied into the run and the knobs
    pointed at the copies (`run_inputs`); ``values`` as they are when nothing copies them."""
    copier = _input_copier()
    return values if copier is None else copier(Path(workdir), mode, values, project=project)


def copy_inputs_state(workdir: Path, mode: Any, state: dict[str, Any], *,
                      project: Path | None = None) -> dict[str, Any]:
    """`copy_inputs` on a mode state's knob values: the spine lowers a state, not values."""
    knobs = dict(state.get("knobs") or {})
    values = {name: entry.get("value") for name, entry in knobs.items() if isinstance(entry, dict)}
    copied = copy_inputs(workdir, mode, values, project=project)
    changed = {name: value for name, value in copied.items()
               if name in knobs and value != values.get(name)}
    if not changed:
        return state
    return {**state, "knobs": {**knobs, **{name: {**knobs[name], "value": value}
                                           for name, value in changed.items()}}}


NETWORK_HINT = ("Network is off for this tool; the package can set NETWORK = True "
                "or the run can pass --network / set REFACTORY_RUN_NETWORK=1.")


def fence_config(run: Path) -> dict[str, Any]:
    """The run fence's settings (`run_fence_plugin.mjs`): the run, where it logs, and the
    folders inside other runs it may read (`Confinement.allow`)."""
    found = find(run)
    network = (found is not None and found.network) or os.environ.get(NETWORK_ENV) == "1"
    return {"run": str(Path(run).resolve()), "markers": list(RUN_MARKERS),
            "log": str(Path(run).resolve() / FOLDER / TOOL_LOG),
            "allow": list(found.allow) if found is not None else [],
            "deny": [str(inputs_store())],
            "networkHint": "" if network else NETWORK_HINT}
