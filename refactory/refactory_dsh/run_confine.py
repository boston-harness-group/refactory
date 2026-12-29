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
  Maven, Gradle, the JVM's temporary folder, ``XDG_CACHE_HOME``) point inside the run, so
  installs work, from a cold cache. Under
  bubblewrap ``/tmp`` is the command's own; under Landlock a second Landlock layer blocks
  ``/tmp`` writes with EPERM (the full shield with user namespaces gives an ephemeral
  ``/tmp``; the ``landlock-restrict`` fallback achieves the same through Landlock layer
  intersection); under Seatbelt (macOS) the shield's profile refuses writes to the shared
  ``/tmp`` (``/private/tmp``) and everywhere but the run, its temporary folder (kept
  between the agent's commands) and the folders it is given; package code gets a short
  temporary folder of its own for each process (`run_shield.sh`).

The same shield covers the person's credentials, drops credential variables and closes
unix sockets outside the run on Linux and macOS (`shield`). A hand-written mode's agents
get the cover alone (`agent_cover`): on macOS they keep the writes DSH's own profile gives
them (their workspace, the shared ``/tmp`` and DSH's temporary folder).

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

import functools
import inspect
import json
import os
import sys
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
#: Where refactory itself once put an agent's temporary folder, inside ``.refactory``,
#: which the shield makes read only to a built mode's agent (`reach_scan` still knows it).
OLD_AGENT = Path(".refactory") / "agent"


def agent_tmp(run: Path | str) -> Path:
    """The temporary folder of the agents of the run in ``run``: the one place both
    runtimes and `Confinement.environment` take it from. In the run, so a confined agent
    may write it, and outside ``.refactory``, which is read only to it."""
    return Path(run) / AGENT / "tmp"


def agent_environment(run: Path | str) -> dict[str, str | None]:
    """``TMPDIR``, ``TMP`` and ``TEMP`` for an agent confined to the run in ``run``
    (`agent_tmp`), with the folder made: what the walker and the spine's worker node hand
    an agent that works in the run itself."""
    tmp = agent_tmp(run)
    tmp.mkdir(parents=True, exist_ok=True)
    return dict.fromkeys(("TMPDIR", "TMP", "TEMP"), str(tmp))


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

#: Set to 1 in a process the shield already holds (a shielded op, a shielded smoke): the
#: package code it starts is behind the same shield, so none is put in front of it again.
#: Set only by the shield's callers here, for what they start.
SHIELDED_ENV = "REFACTORY_SHIELDED"
#: What `code_shield` tells `run_shield.sh`'s Landlock arms to keep readable from the
#: shared /tmp, and writable besides the run (colon-separated).
SHIELD_READS_ENV = "REFACTORY_SHIELD_READS"
SHIELD_WRITES_ENV = "REFACTORY_SHIELD_WRITES"
#: Folders besides the run that shielded package code may write, handed down to the
#: processes this one starts (`also_write`).
ALSO_WRITES_ENV = "REFACTORY_ALSO_WRITES"
#: The credential paths the environment of the process that started a smoke names
#: (`_named_by_environment`), handed down because the smoke's own environment is scrubbed.
COVERED_ENV = "REFACTORY_COVERED_PATHS"

#: ``by`` for a run create's smoke started: its package has no ``.origin.json`` yet, so a
#: run start that finds none keeps this record rather than clearing it.
SMOKE = "create-smoke"
#: ``by`` for a run of an installed package create or edit built.
ORIGIN = "origin"
#: The trust `registry.add` and `registry.import_package` record for a package from
#: outside. A package with no create provenance is not confined (`is_built` is false):
#: it runs with the person's access, like any code they install.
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
    """A built mode's code or agents cannot be walled off here, and nobody opted out
    (``workspace.UNCONFINED_OPT_IN``): on Linux and macOS the run is refused, never run
    unconfined."""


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
        return agent_tmp(self.run)

    def environment(self) -> dict[str, str | None]:
        """The agent's environment: a temporary folder and package caches in the run.

        ``HOME`` stays the person's, read only, so their git and pip settings still apply;
        what a tool would write there fails instead. A ``pip install --user`` therefore
        fails: install into a virtual environment in the run. Every variable naming a socket
        outside the run (`SOCKET_ENV`) is removed (None).

        A JVM takes neither its home nor its temporary folder from the environment (it asks
        the account and uses ``/tmp``), so Maven and Gradle are told theirs in the run too
        (`_jvm_environment`): this holds for an agent's command, whose ``HOME`` is the
        person's, and for package code, whose ``HOME`` is its run folder (`sandbox`).
        """
        tmp, cache = self.tmp(), self.run / AGENT / "cache"
        for folder in (tmp, cache):
            folder.mkdir(parents=True, exist_ok=True)
        return {"TMPDIR": str(tmp), "TMP": str(tmp), "TEMP": str(tmp),
                "XDG_CACHE_HOME": str(cache), "UV_CACHE_DIR": str(cache / "uv"),
                "PIP_CACHE_DIR": str(cache / "pip"), "npm_config_cache": str(cache / "npm"),
                "npm_config_store_dir": str(cache / "pnpm-store"),
                **_jvm_environment(tmp, cache),
                **dict.fromkeys(SOCKET_ENV)}


def _jvm_option(name: str, value: Path) -> str:
    """``-Dname=value`` as ``JAVA_TOOL_OPTIONS`` takes it (`_jvm_quoted`)."""
    return _jvm_quoted(f"-D{name}={value}")


def _jvm_quoted(option: str) -> str:
    """One option as ``JAVA_TOOL_OPTIONS`` takes it: quoted when it has whitespace (the
    JVM splits the variable on it and honours quotes)."""
    if not any(character.isspace() for character in option):
        return option
    quote = "'" if '"' in option else '"'
    return f"{quote}{option}{quote}"


def _jvm_environment(tmp: Path, cache: Path) -> dict[str, str]:
    """Where a JVM build tool of a confined run keeps its files: in the run's cache, as pip
    and npm do.

    - ``JAVA_TOOL_OPTIONS`` (every JVM reads it, and says so in one line on stderr) sets:
      ``java.io.tmpdir``, the run's temporary folder, because a JVM ignores ``TMPDIR`` and
      the shield refuses writes to ``/tmp``; ``user.home``, a folder in the run's cache,
      because a JVM takes its home from the account whatever ``HOME`` says, and Maven
      would read the person's ``~/.m2/settings.xml`` there, which is covered
      (`CREDENTIALS`) and stops Maven when it cannot be read: the run's JVM home holds a
      settings file with only their mirrors and proxies instead (`_maven_settings`); ``maven.repo.local``,
      Maven's local repository, in the run; and ``maven.repo.local.tail`` (Maven 3.9),
      the person's own repository when there is one, read after it and never written,
      so a build whose dependencies they already have needs no network. System
      properties rather than ``MAVEN_OPTS``, which the ``mvn`` script splits on spaces
      without honouring quotes. Ours come after what is kept of the person's own
      options (`_persons_jvm_options`: their proxy, trust store and JVM flags), so ours win.
    - ``MAVEN_USER_HOME`` is where the Maven wrapper (``mvnw``) unpacks its distribution.
    - ``GRADLE_USER_HOME`` is Gradle's whole home (caches, wrapper distributions,
      daemons), so the person's ``~/.gradle`` is not read at all.

    Under a heap cap (a smoke's, `sandbox.run_sandboxed`) the JVM is also told the heap
    that fits it (`sandbox._jvm_heap_option`): it would size its heap from the machine's
    memory and die on the cap."""
    from refactory_dsh.sandbox import _data_limit_mb, _jvm_heap_option

    m2, home, persons = cache / "m2", cache / "jvm-home", _homes()[0] / ".m2"
    home.mkdir(parents=True, exist_ok=True)
    _maven_settings(persons / "settings.xml", home / ".m2" / "settings.xml")
    options = [_jvm_option("java.io.tmpdir", tmp), _jvm_option("user.home", home),
               _jvm_option("maven.repo.local", m2 / "repository"),
               _jvm_option("maven.repo.local.tail", persons / "repository")
               if (persons / "repository").is_dir() else "",
               _jvm_heap_option(_data_limit_mb())]
    return {"JAVA_TOOL_OPTIONS": _after(_persons_jvm_options(os.environ.get("JAVA_TOOL_OPTIONS", "")),
                                        " ".join(option for option in options if option)),
            "MAVEN_USER_HOME": str(m2), "GRADLE_USER_HOME": str(cache / "gradle")}


def _after(theirs: str, ours: str) -> str:
    """``ours`` after ``theirs``, once: a process a confined run starts already has ours."""
    return theirs if ours in theirs else " ".join(part for part in (theirs.strip(), ours) if part)


#: What a confined run's JVMs keep of the person's own ``JAVA_TOOL_OPTIONS``: where their
#: network's proxy and trust store are (never a password), the JVM's own ``-X``/``-XX``
#: flags, and the folders a run that started this one already set (`_jvm_environment`).
#: Any other option may carry a credential under any name, so none is passed.
_JVM_KEPT = __import__("re").compile(
    r"-D(?:https?\.proxyHost|https?\.proxyPort|http\.nonProxyHosts|javax\.net\.ssl\.trustStore"
    r"|javax\.net\.ssl\.trustStoreType|java\.net\.useSystemProxies|java\.net\.preferIPv4Stack"
    r"|https\.protocols|java\.io\.tmpdir|user\.home|maven\.repo\.local(?:\.tail)?)(?:=|$)"
    r"|-X")


@functools.lru_cache(maxsize=8)
def _persons_jvm_options(value: str) -> str:
    """The options of the person's own ``JAVA_TOOL_OPTIONS`` a confined run's JVMs keep
    (`_JVM_KEPT`). The others are left out, and named once in one line: their names,
    never their values. A value that cannot be split into options is left out whole."""
    import re
    import shlex

    try:
        options = shlex.split(value)
    except ValueError:
        options, dropped = [], ["all of it (its quotes do not match)"]
    else:
        dropped = sorted({re.split(r"[=:]", option, maxsplit=1)[0] for option in options
                          if not _JVM_KEPT.match(option)})
    if dropped:
        print("refactory: run warning: this run's commands do not get these of your "
              f"JAVA_TOOL_OPTIONS: {', '.join(dropped)} (only proxy, trust store and -X options "
              "are kept)", file=sys.stderr)
    return " ".join(_jvm_quoted(option) for option in options if _JVM_KEPT.match(option))


def _maven_settings(source: Path, copy: Path) -> Path | None:
    """What a confined run's Maven needs of the person's settings (``source``), written
    new into the run's JVM home (``copy``); None when they have none. Only where their
    repositories are reached: each mirror's id, URL (without any ``user:password@``) and
    what it mirrors (all of the URL up to its last ``@`` is left out: a password may
    hold ``/`` or ``@``), and each proxy's host, port, protocol, exceptions and whether it is
    on. Nothing else is copied: servers, profiles and their properties can hold a
    credential under any name. Written once per run; a file that is not XML gives empty
    settings."""
    import re
    import xml.etree.ElementTree as ET

    if copy.is_file():
        return copy
    if not source.is_file():
        return None
    settings = ET.Element("settings")
    try:
        root = ET.parse(source).getroot()
    except ET.ParseError:
        root = ET.Element("settings")
    except OSError:
        return None

    def named(element: ET.Element, name: str) -> list[ET.Element]:
        return [child for child in element if child.tag.rpartition("}")[2] == name]

    for group, entry, fields in (("mirrors", "mirror", ("id", "mirrorOf", "url")),
                                 ("proxies", "proxy", ("id", "active", "protocol", "host", "port",
                                                       "nonProxyHosts"))):
        kept = ET.SubElement(settings, group)
        for found in (item for parent in named(root, group) for item in named(parent, entry)):
            written = ET.SubElement(kept, entry)
            for field in fields:
                for value in named(found, field)[:1]:
                    text = (value.text or "").strip()
                    ET.SubElement(written, field).text = (
                        re.sub(r"(?<=://).*@", "", text) if field == "url" else text)
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_text(ET.tostring(settings, encoding="unicode") + "\n")
    return copy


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


def _load_credential_store(store: Path) -> dict[str, Any]:
    """A ``.credentials.yaml`` parsed; a malformed one raises with its name, as DSH itself
    refuses to start on it."""
    import yaml
    try:
        data = yaml.safe_load(store.read_text()) or {}
    except yaml.YAMLError as exc:
        raise RuntimeError(
            f"refactory: cannot parse credential store {store}: {exc}"
        ) from exc
    return data if isinstance(data, dict) else {}


def _read_credential_store_key(store: Path, env_name: str) -> str | None:
    """Read one key from a ``.credentials.yaml`` (version-1 ``refs`` section)."""
    refs = _load_credential_store(store).get("refs") or {}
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


def _dsh_homes(dsh_home: Path | None) -> list[str]:
    """The DSH home and the model home a lookup reads, each once."""
    from refactory_dsh import dsh_profile
    return list(dict.fromkeys(
        str(h) for h in (dsh_profile.dsh_home(dsh_home), dsh_profile.model_home(dsh_home))))


def _find_setting(name: str, homes: list[str]) -> str | None:
    """``name``'s value where a worker's setting is kept: this process's environment, then
    each home's ``.env``, then its credential store (``.credentials.yaml``)."""
    value = (os.environ.get(name) or "").strip()
    if value:
        return value
    for home_str in homes:
        real_home = Path(home_str)
        value = _read_dotenv_key(real_home / ".env", name)
        if value:
            return value
        store = real_home / ".credentials.yaml"
        if store.is_file():
            value = _read_credential_store_key(store, name)
            if value:
                return value
    return None


#: What a provider that needs no key reads from its environment instead, by route. pi-ai's
#: ``google-vertex`` route (Gemini, and Claude through the pi-ai patch) names its Google
#: Cloud project and location there, and finds Application Default Credentials through
#: ``GOOGLE_APPLICATION_CREDENTIALS`` or ``~/.config/gcloud``. A confined or sandboxed
#: model worker has none of the person's environment, DSH home ``.env`` or HOME, so these
#: are found in the trusted process and granted the way a key is.
PROVIDER_SETTINGS: dict[str, tuple[str, ...]] = {
    "google-vertex": ("GOOGLE_CLOUD_PROJECT", "GCLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION",
                      "GOOGLE_APPLICATION_CREDENTIALS"),
}
#: Where gcloud keeps Application Default Credentials, under the person's own HOME.
_ADC_FILE = Path(".config") / "gcloud" / "application_default_credentials.json"
#: The scope of the credential records DSH's pi-ai adapter keeps a provider's sign-in under
#: (``records: llm-pi-ai/<provider>`` in ``.credentials.yaml``).
_SIGN_IN_SCOPE = "llm-pi-ai"


def _signed_in_settings(provider: str, homes: list[str]) -> dict[str, str]:
    """The settings a sign-in through DSH stored for ``provider``: the ``env`` of its
    ``llm-pi-ai/<provider>`` record, in the first home whose credential store has one.
    pi-ai's Vertex sign-in keeps the project, location and credentials file there."""
    for home_str in homes:
        store = Path(home_str) / ".credentials.yaml"
        if not store.is_file():
            continue
        records = _load_credential_store(store).get("records") or {}
        record = records.get(f"{_SIGN_IN_SCOPE}/{provider}") if isinstance(records, dict) else None
        env = record.get("env") if isinstance(record, dict) else None
        if isinstance(env, dict):
            return {str(name): value.strip() for name, value in env.items()
                    if isinstance(value, str) and value.strip()}
    return {}


def provider_settings(provider: str, *, dsh_home: Path | None = None) -> dict[str, str]:
    """The settings ``provider`` authenticates with instead of a key (`PROVIDER_SETTINGS`);
    ``{}`` for a provider that has none. A sign-in through DSH's provider login keeps them
    in its credential record (`_signed_in_settings`), which pi-ai reads first; otherwise
    they are found where a key would be (`_find_setting`).

    A worker whose HOME is its own folder cannot find gcloud's default credentials file,
    so, when no ``GOOGLE_APPLICATION_CREDENTIALS`` is set, the file under the person's own
    home (the account's, `_homes`) is named in its place."""
    names = PROVIDER_SETTINGS.get(provider, ())
    if not names:
        return {}
    homes = _dsh_homes(dsh_home)
    signed_in = _signed_in_settings(provider, homes)
    found = {name: value for name in names
             if (value := signed_in.get(name) or _find_setting(name, homes))}
    if "GOOGLE_APPLICATION_CREDENTIALS" in names and "GOOGLE_APPLICATION_CREDENTIALS" not in found:
        default = _homes()[0] / _ADC_FILE
        if default.is_file():
            found["GOOGLE_APPLICATION_CREDENTIALS"] = str(default)
    return found


#: The names of variables only a model worker may have, colon-separated: the keys the
#: trusted parent of a check found for the run's providers and handed down
#: (`worker_keys`). Whatever they are called, they are dropped from a package's code and
#: from an agent's commands (`sandbox.declared_key_variables`), and handed on to the
#: spine's node commands for each node's worker (``startup.ts``). Names, never values.
WORKER_ONLY_ENV = "REFACTORY_WORKER_ONLY"


class WorkerKeyMissing(RuntimeError):
    """A provider's key is nowhere refactory looks for it: the environment's fault, never
    the code's under test."""

    def __init__(self, variable: str, provider: str, home: Path | None, message: str) -> None:
        super().__init__(message)
        self.variable, self.provider, self.home = variable, provider, home


def worker_keys(context: dict[str, Any]) -> dict[str, str]:
    """The key of each provider the routes of ``context`` name (a model client's
    `context()`), found here, in the trusted process: the environment first, then the DSH
    home's ``.env``, then its credential store (`_confined_api_key`); for a provider that
    needs no key, the settings it reads instead (`provider_settings`). For a process that
    is about to lose its environment (a sandboxed check of a package): it hands these to
    the run's model workers, and names them in `WORKER_ONLY_ENV`.

    Raises `WorkerKeyMissing` when the run's own provider needs a key that is nowhere. A
    provider only a role or a node route names is looked for and left out when it has
    none: the run says so itself if it ever reaches that route."""
    home = Path(context["dsh_home"]) if context.get("dsh_home") else None
    declared = context.get("provider_config") or {}
    routes = [context, *(context.get("role_routes") or {}).values(),
              *(context.get("node_routes") or {}).values()]
    found: dict[str, str] = {}
    for index, route in enumerate(routes):
        provider = str((route or {}).get("provider") or "") if isinstance(route, dict) else ""
        if not provider or (route.get("worker_backend") or context.get("worker_backend") or "dsh") != "dsh":
            continue
        entry = declared.get(provider) if isinstance(declared, dict) else None
        named = entry.get("apiKeyEnv") if isinstance(entry, dict) else None
        try:
            key = _confined_api_key({"provider": provider}, dsh_home=home,
                                    api_key_env=named if isinstance(named, str) else None)
        except WorkerKeyMissing:
            if index == 0:
                raise
            continue
        if key is not None:
            found[key[0]] = key[1]
        found.update(provider_settings(provider, dsh_home=home))
    return found


def _confined_api_key(route: dict[str, Any], *, dsh_home: Path | None = None,
                      api_key_env: str | None = None) -> tuple[str, str] | None:
    """The provider API key env var name and value for a confined run, or ``None``.

    Reads from the parent's environment, then the real DSH home's ``.env``,
    then the credential store (``.credentials.yaml``).  When *api_key_env* is
    given (the profile's ``apiKeyEnv`` for this provider), that ref name is
    tried first at every step — the standard provider env var is a fallback.
    When *api_key_env* is not given, the profile's ``cordis.patch.yml`` is read
    to discover it.

    A provider that is not one of the built-in ones is granted the key its own
    declaration names (*api_key_env*, or the profile's), and needs none when nothing
    names one.

    Returns ``None`` (no key needed) when ``credential_source`` reports Vertex
    or a base-URL proxy — those authenticate without an API key.

    Raises ``RuntimeError`` when the provider is known and no authentication
    source is configured at all.
    """
    from refactory_dsh.model import PROVIDER_KEY_BY_ROUTE

    provider = route.get("provider", "")
    env_name = PROVIDER_KEY_BY_ROUTE.get(provider)
    homes = _dsh_homes(dsh_home)
    if not api_key_env:
        for home_str in homes:
            api_key_env = _profile_api_key_env(Path(home_str), provider)
            if api_key_env:
                break
    # Any other provider (a ``provider_config`` entry of ``refactory.workers.json``) names
    # its key itself (``apiKeyEnv``, which the worker's patch declares to DSH too): granted
    # exactly as a built-in provider's is. No key is needed only when nothing names one.
    names = list(dict.fromkeys(filter(None, [api_key_env, env_name])))
    if not names:
        return None
    built_in = env_name is not None
    env_name = env_name or names[0]
    # The name the provider's own declaration gives comes first, wherever it is kept: a
    # worker asks for that variable, so a built-in name that merely happens to be
    # exported must not be taken in its place when the declared one is in a file.
    for name in names:
        value = _find_setting(name, homes)
        if value:
            return name, value
    from refactory_dsh.model import credential_source
    cred = credential_source(home=dsh_home)
    # Vertex or a base-URL proxy authenticates a built-in provider without a key. A
    # provider that declares its own key variable is asking for that variable.
    if built_in and cred.get("configured"):
        return None
    raise WorkerKeyMissing(
        env_name, provider, Path(homes[0]) if homes else None,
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
    # A stand-in for a mode that is only ever imported behind the shield says where its
    # package is (`shielded_package`): the import system here never saw it.
    from refactory_dsh.shielded_package import ROOT_ATTRIBUTE

    if getattr(cls, ROOT_ATTRIBUTE, None):
        return parts[1], Path(getattr(cls, ROOT_ATTRIBUTE))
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
    """Whether the package in ``root`` is code a model wrote, by its ``.origin.json``:
    ``"confined": true`` (what create and edit record now), ``"trust": "generated"`` (what
    create recorded before 0.6.0), or ``"draft": true`` (a run's best attempt, delivered
    for the person to look at). Not a package without a record or one added from outside
    (``imported``, `registry.add`), not a promoted one (``trusted``), and not one refactory
    ships: ``counting_pack`` carries the record of the create run that first wrote it, and
    is part of the reviewed checkout."""
    if root is None:
        return False
    recorded = _origin(root)
    if recorded is None:
        return False
    if recorded.get("confined") is True:
        return True
    if Path(root).resolve().parent == SHIPPED_PACKAGES:
        return False
    return recorded.get("trust") == "generated" or recorded.get("draft") is True


#: Where the packages refactory ships live: beside this package, in the checkout or the
#: installed distribution.
SHIPPED_PACKAGES = Path(__file__).resolve().parents[1] / "refactory_packages"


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


def mark_run(workdir: Path, mode: Any, *, granted_secrets: tuple[str, ...] = (),
             graph: Any = None, require: bool = False) -> bool:
    """At a run's start, on either runtime: record whether its agents are confined.

    ``require`` (what both runtimes' run starts pass) refuses a confined run this machine
    cannot shield, before any of it runs (`require_shield`).

    The record is written for a built package's mode and removed for any other, so a
    folder that once held a built mode's run does not confine the next. A record create's
    smoke wrote (`SMOKE`) is kept: the package it builds has no ``.origin.json`` yet.
    Returns whether the run is confined.

    It also records the environment of the package's own libraries for the run's agents
    (`package_env.mark_run`), on every run, confined or not.  When ``graph`` is given (a
    chain), per-node environments are recorded so each stage's agents use the right one.
    """
    package, root = package_root(mode)
    from refactory_dsh import package_env

    package_env.mark_run(Path(workdir), root, graph=graph)
    path = Path(workdir) / RECORD
    if is_built(root):
        found = _read(path) if path.is_file() else {}
        _net = approved_network(root)
        mark(workdir, package=package, by=ORIGIN, allow=tuple(found.get("allow") or ()),
             network=_net, granted_secrets=granted_secrets)
        if require:
            require_shield(Confinement(Path(workdir).resolve(), package, ORIGIN,
                                       network=_net))
        return True
    if path.is_file() and _read(path).get("by") == SMOKE:
        _remember(Path(workdir).resolve())
        if require:
            require_shield(find(Path(workdir)) or Confinement(Path(workdir).resolve(), package, SMOKE))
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
    """What a person is told when a built mode cannot be walled off here: what happened,
    why, what to install, and how to run it anyway."""
    from refactory_dsh.workspace import UNCONFINED_OPT_IN

    name = confinement.package or "this mode"
    return (f"refactory did not run {name}: a model wrote its code, and nothing on this machine "
            f"can keep that code and its agents away from your keys and inside the run folder "
            f"{confinement.run} ({why}). {_remedy(why)}; or set "
            f"{UNCONFINED_OPT_IN[0]}={UNCONFINED_OPT_IN[1]} to run it with your account's full access")


def _remedy(why: str = "", again: str = "run it again") -> str:
    """What a refusal tells a person to do so the shield works here, for the reason
    ``why`` it did not: on Linux, install bubblewrap; on macOS, where Seatbelt is always
    there, what that reason calls for -- run refactory outside the other sandbox that
    keeps a profile from applying, or move a path a profile cannot name. Any other reason
    is to be fixed as it says, without saying Seatbelt failed: the runner that failed may
    not have been Seatbelt (a Linux runner a caller stood in for macOS's)."""
    if sys.platform != "darwin":
        return f"Install bubblewrap (`apt install bubblewrap` or `dnf install bubblewrap`) and {again}"
    if "cannot apply a profile" in why or "sandbox_apply" in why:
        return ("macOS's Seatbelt (sandbox-exec) could not confine it here, which happens inside "
                f"another sandbox: run refactory outside it and {again}")
    if "cannot name the path" in why:
        return ("macOS's Seatbelt (sandbox-exec) cannot name that path in its profile: move or "
                f"rename it and {again}")
    return f"On macOS the shield runs under Seatbelt (sandbox-exec): fix what is said above and {again}"


def _shielded_platform() -> bool:
    """Whether this platform has the shield (`shield`): Linux (bubblewrap or Landlock) and
    macOS (Seatbelt). The one gate every caller asks."""
    return sys.platform.startswith("linux") or sys.platform == "darwin"


def require_shield(confinement: Confinement) -> None:
    """At the start of a confined run on a platform with the shield (`_shielded_platform`:
    Linux, macOS): refuse it (`ConfinementRefused`) when nothing here can wall off its
    package's code, unless the person opted out (``workspace.UNCONFINED_OPT_IN``), which is
    said in one line. Nothing on another platform, and nothing in a process the shield
    already holds (`SHIELDED_ENV`)."""
    if not _shielded_platform() or os.environ.get(SHIELDED_ENV) == "1":
        return
    if _opted_out():
        from refactory_dsh import target_guard
        from refactory_dsh.workspace import UNCONFINED_OPT_IN

        # Once for a package in a run and the runs it starts, not once per inner run.
        who = confinement.package or "this mode"
        target_guard.warn_once(
            f"unconfined:{who}",
            f"{UNCONFINED_OPT_IN[0]}={UNCONFINED_OPT_IN[1]} is set: "
            f"{who}'s code and agents run with your "
            "account's full access and can read your keys")
        return
    runner, why = code_shield(confinement)
    if runner is None:
        raise ConfinementRefused(refusal(confinement, why))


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


@functools.lru_cache(maxsize=1)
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


#: The person's credentials under their home, which model-written code and an agent's
#: command must not read (an ssh key would take it to ``ssh localhost`` and out of its
#: confinement): an empty folder over each folder, /dev/null over each file
#: (`run_shield.sh`). These are the places known tools keep theirs; `CREDENTIAL_PATTERNS`,
#: `DSH_HOME_MARKER`, `CREDENTIAL_NESTED` and the files credential variables name cover the rest
#: (`_credential_paths`, the one list every shield uses).
CREDENTIALS = (".ssh", ".gnupg", ".config/gh", ".config/hub", ".aws", ".azure", ".config/gcloud",
               ".docker", ".kube", ".netrc", ".git-credentials", ".config/git/credentials",
               ".huggingface", ".cache/huggingface/token", ".pypirc", ".npmrc", ".yarnrc",
               ".terraform.d", ".vault-token", ".password-store", ".local/share/keyrings",
               ".claude", ".claude.json", ".codex", ".config/anthropic",
               ".config/openai", ".dsh", ".config/rclone", ".s3cfg", ".boto", ".pgpass",
               ".my.cnf", ".refactory/confined-inputs",
               # The JVM build tools' own settings (Maven, Gradle and its init scripts, Ivy,
               # sbt, Coursier) hold repository passwords and tokens; the artifact caches
               # beside them hold none and stay readable.
               ".m2/settings.xml", ".m2/settings-security.xml", ".m2/settings-security4.xml",
               ".gradle/gradle.properties", ".gradle/init.gradle", ".gradle/init.d",
               ".ivy2/.credentials", ".sbt", ".config/coursier")
#: Key files people keep by habit rather than by a tool's convention: a file directly in
#: the home whose name matches one of these (case-blind) is covered. Files only: a folder
#: that merely has ``token`` in its name is left alone.
CREDENTIAL_PATTERNS = (".env", ".env.*", ".*-key", ".*_key", ".*token*", ".*secret*",
                       ".*credential*")
#: What marks a folder directly in the home as a DSH home, wherever it is kept and
#: whatever it is called: its credential store. The whole folder is covered, as ``~/.dsh``
#: is (its sessions and stores hold transcripts).
DSH_HOME_MARKER = ".credentials.yaml"
#: Key files one folder below the home: a project's dotenv.
CREDENTIAL_NESTED = (".env",)


def _homes() -> list[Path]:
    """The person's home as the account says, and ``HOME`` when it differs (a smoke's is
    its own folder)."""
    import pwd

    homes = [Path(pwd.getpwuid(os.getuid()).pw_dir)]
    if os.environ.get("HOME") and Path(os.environ["HOME"]) not in homes:
        homes.append(Path(os.environ["HOME"]))
    return homes


def _named_by_environment(granted: tuple[str, ...] = ()) -> list[Path]:
    """The credential paths only this process's environment names: the DSH homes, Hugging
    Face's token, each file a credential variable names, and what the process that
    started this one found the same way (`COVERED_ENV`: a smoke's environment is
    scrubbed, so it is told)."""
    from refactory_dsh.sandbox import names_a_credential_file

    found: list[Path] = []
    for name in ("DSH_HOME", "REFACTORY_MODEL_DSH_HOME", "HF_HOME"):
        if os.environ.get(name):
            found.append(Path(os.environ[name]) / ("token" if name == "HF_HOME" else ""))
    if os.environ.get("XDG_CACHE_HOME"):
        found.append(Path(os.environ["XDG_CACHE_HOME"]) / "huggingface" / "token")
    for name, value in sorted(os.environ.items()):
        if name in granted or name == COVERED_ENV or not names_a_credential_file(name):
            continue
        found += [Path(part) for part in value.split(os.pathsep)
                  if part.startswith("/") and os.path.isfile(part)]
    found += [Path(part) for part in os.environ.get(COVERED_ENV, "").split(os.pathsep) if part]
    return [path for path in found if path.exists() or path.is_symlink()]


def _credential_paths(granted: tuple[str, ...] = (), *, colons: bool = False) -> list[str]:
    """Every credential path that exists here, the one list each shield covers:

    - `CREDENTIALS` under the person's home;
    - files directly in the home named like a key (`CREDENTIAL_PATTERNS`); each folder
      directly in it that is a DSH home (`DSH_HOME_MARKER`), whole; and the
      `CREDENTIAL_NESTED` files of the others;
    - the DSH homes, and Hugging Face's token wherever its environment puts it;
    - each file a credential variable names (``GOOGLE_APPLICATION_CREDENTIALS``,
      ``AWS_SHARED_CREDENTIALS_FILE``, ``KUBECONFIG`` ...:
      `sandbox.names_a_credential_file`), unless the package was granted that variable
      (``granted``). Files only (``GITHUB_WORKSPACE`` names a whole checkout), and not
      a CI runner's own command files (``GITHUB_OUTPUT``, `sandbox.RUNNER_FILE_VARIABLES`);
    - where originals of inputs are kept, and what the process that started this one
      found in its environment (`COVERED_ENV`, `_named_by_environment`).

    A path with ``:`` in its name (``~/.a:token``) cannot travel in `run_shield.sh`'s
    colon-separated cover, so it is left out unless ``colons``: Seatbelt names each path
    in its profile, where a ``:`` is no obstacle (`_seatbelt_shield`), and asks for them.
    """
    import fnmatch

    found: list[Path] = []
    for home in _homes():
        found += [home / name for name in CREDENTIALS]
        try:
            entries = sorted(home.iterdir())
        except OSError:
            entries = []
        for entry in entries:
            try:
                folder = entry.is_dir()
            except OSError:
                continue
            if folder and (entry / DSH_HOME_MARKER).is_file():
                found.append(entry)
            elif folder:
                found += [entry / name for name in CREDENTIAL_NESTED if (entry / name).is_file()]
            elif any(fnmatch.fnmatchcase(entry.name.lower(), pattern) for pattern in CREDENTIAL_PATTERNS):
                found.append(entry)
    found += _named_by_environment(granted)
    found.append(inputs_store())
    texts = {str(path).rstrip("/") or "/" for path in found
             if path.exists() or path.is_symlink()}
    # One order whatever found them and whenever (a walker and a spine cover the same
    # paths in the same order), and nothing listed that a covered folder already hides.
    seen: list[str] = []
    for text in sorted(text for text in texts if colons or ":" not in text):
        if not any(text.startswith(f"{kept}/") and os.path.isdir(kept)
                   and not os.path.islink(kept) for kept in seen):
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


def approved_network(root: Path | None) -> bool:
    """Whether the package declares NETWORK and that declaration is approved.

    For a model-written package without a matching approval hash, returns False
    even when ``NETWORK = True`` is declared: the person did not approve the
    network access, and the run must pass ``--network`` or set
    ``REFACTORY_RUN_NETWORK=1`` to get it.  Packages that are not model-written,
    and those with a valid approval hash, are unchanged.
    """
    if not declares_network(root):
        return False
    if not is_built(root):
        return True
    from refactory_dsh.secrets import is_approved, DUMMY_ENV
    if is_approved(root):
        return True
    if os.environ.get(DUMMY_ENV) == "1":
        return True
    if os.environ.get(NETWORK_ENV) == "1":
        return True
    raise RuntimeError(
        "refactory: this package declares NETWORK = True but its network access "
        "was not approved at install time. To allow it, set "
        f"{NETWORK_ENV}=1 (any command), or pass --network to refactory run")


def _read_grants(covered: list[str], opened: list[str] | None = None) -> list[str]:
    """What a command may read when only Landlock confines it (``landlock-restrict``), as
    `shield_grants.read_grants` finds it now. The shield's script asks again each time it
    starts a command (`run_shield.sh`); this is for the check and the warning at set-up."""
    from refactory_dsh import shield_grants

    return shield_grants.read_grants(covered, opened, homes=_homes(),
                                     package_envs=os.environ.get("REFACTORY_PACKAGE_ENVS"))


def shield(kind: str, runtime_root: Path | None, confinement: Confinement,
           root: Path, *, granted: tuple[str, ...] = (),
           keep_record: bool = True,
           also_cover: tuple[Path | str, ...] = (),
           cover_only: bool = False,
           also_keep: tuple[str, ...] = (),
           drop: tuple[str, ...] = (),
           writes: tuple[str, ...] = ()) -> tuple[tuple[str, ...] | None, str]:
    """The command runner for an agent confined to ``root`` under DSH's ``kind`` runner, and
    "" -- or None and why what lies outside the run cannot be closed here.

    `run_shield.sh` gives each command its own /tmp, /run/user, /proc and network (outbound
    through pasta when the package declares NETWORK, never the host's loopback), covers the
    known socket files and the person's credentials, drops credential variables, and makes
    the run's .refactory read only. Under bubblewrap it adds those to bubblewrap's profile;
    under Landlock, which governs none of them, it needs unprivileged user namespaces.
    Under Seatbelt (macOS, `_seatbelt_shield`) a profile does it: the credentials and
    socket files unreadable and unreachable, writes only in the run, the run's temporary
    folder and ``writes``, unix sockets only in the run, the network closed but for
    NETWORK's outbound (never the host's loopback), other processes hidden.

    Without user namespaces, the full shield is unavailable but a Landlock-only restriction
    still blocks ``/tmp`` writes: a second Landlock layer that grants only the run folder
    intersects with DSH's outer layer (which grants the workspace and ``/tmp``), so the
    effective writable set is the run folder alone. Sockets, credentials and PID isolation
    need mount namespaces and are not covered in this case; credential environment variables
    are still dropped. Both runtimes reach here through the same ``DshModelClient`` path.

    ``keep_record=False`` leaves the run's ``.refactory`` writable: a package's code step
    keeps the run's own books there (`code_shield`). ``also_cover`` are credential paths
    the caller knows beyond `_credential_paths`: the DSH homes this model call really uses
    (`apply`), which a smoke's scrubbed environment does not name.
    ``cover_only`` is the shield of an agent of a hand-written mode (`agent_cover`): the
    credential paths read empty and credential variables are dropped, and nothing else
    changes -- the network, /tmp, sockets and processes stay as DSH's own policy leaves
    them (``asis`` to the script); on macOS its writes stay DSH's write set, and every
    unix socket is closed but its own (in its workspace, and in the folder of its own
    inside DSH's temporary folder that its TMPDIR names). ``drop`` are variables to take out
    whatever they are called, with each key variable the run's provider settings name
    (`sandbox.declared_key_variables`): a worker authenticates with its provider's key, and
    the commands it runs never see it. ``writes`` are the folders besides the run package
    code may write, for the runner that names them in its own profile (Seatbelt).
    """
    from refactory_dsh.sandbox import declared_key_variables

    named = (set(drop) | declared_key_variables(dict(os.environ))) - set(granted)
    names = ":".join([*granted, *(f"!{name}" for name in sorted(named) if ":" not in name)])
    # Seatbelt names each covered path in its profile, so one with ``:`` in its name is
    # covered there too; the other arms hand the cover over colon-separated.
    by_name = kind == "seatbelt"
    known = _credential_paths(granted, colons=by_name)
    known += [text for text in dict.fromkeys(str(path).rstrip("/") for path in also_cover)
              if text and (by_name or ":" not in text) and text not in known and os.path.exists(text)]
    from refactory_dsh.secrets import DUMMY_ENV
    dummy = os.environ.get(DUMMY_ENV) == "1"
    network = (confinement.network or os.environ.get(NETWORK_ENV) == "1") and not dummy
    launcher = "-"
    if kind == "seatbelt":
        return _seatbelt_shield(confinement, root, known=known, names=names, cover_only=cover_only,
                                keep_record=keep_record, also_keep=also_keep, network=network,
                                writes=writes)
    if kind == "landlock":
        from refactory_dsh.paths import dsh_root
        from refactory_dsh.workspace import _landlock_launcher

        found = _landlock_launcher(Path(runtime_root or dsh_root()).expanduser().resolve())
        if found is None:
            return None, ("DSH's Landlock launcher is not installed" if sys.platform.startswith("linux")
                          else f"Landlock is Linux's, and this machine runs {sys.platform}")
        launcher = str(found)
        if not _user_namespaces():
            # No mount/PID/network namespace, but Landlock layers intersect: a second
            # ruleset that omits /tmp makes /tmp writes fail with EPERM, while $TMPDIR
            # (inside the run) stays writable. Covers both runtimes (spine and walker).
            # Credentials are hidden by granting reads per-entry of / and $HOME, skipping
            # the credential directories. Unix sockets are not a Landlock FS right.
            script = Path(__file__).with_name("run_shield.sh")
            from refactory_dsh import shield_grants

            # The script lists what may be read each time it starts a command
            # (`shield_grants`): its arguments carry the covered paths, the interpreter
            # to ask, and the homes, which are the same for every run of a mode. Listed
            # once here to refuse a machine where the list cannot be handed over, and to
            # say what it cannot hide.
            opened: list[str] = []
            listed = "\n".join(_read_grants(known, opened))
            asks = [sys.executable, os.environ.get("REFACTORY_PACKAGE_ENVS") or "",
                    *(str(home) for home in _homes())]
            if len(listed) > shield_grants.GRANT_BYTES or any(":" in text for text in asks):
                return None, ("without user namespaces Landlock is given each readable path by "
                              "name, and there are too many here")
            return ("/bin/bash", str(script), "refactory-shield", "landlock-restrict",
                    launcher, str(os.getuid()), str(os.getgid()),
                    ":".join(path for path in known if ":" not in path), ":".join(asks),
                    "asis" if cover_only else "none", names), (
                        "Landlock cannot stop a command reaching unix sockets; "
                        "credential files and /tmp writes are blocked"
                        + (f" (not the credential paths under {', '.join(opened)}, which holds "
                           "too many entries to grant one by one)" if opened else ""))
    elif kind != "bwrap":
        return None, f"no socket shield for the {kind} runner"
    import shutil

    if cover_only:
        root = Path(root).resolve()
        cover = [path for path in known if not (Path(path) == root or Path(path) in root.parents)]
        script = Path(__file__).with_name("run_shield.sh")
        # DSH's own profile gives the command a /tmp of its own under bubblewrap: what it
        # needs of refactory there is put back (`_runtime_under_tmp`).
        shown = ":".join(f"+{path}" for path in _runtime_under_tmp(runtime_root, root))
        return ("/bin/bash", str(script), "refactory-shield", kind, launcher, str(os.getuid()),
                str(os.getgid()), ":".join(cover), shown, "asis", names), ""
    if network and shutil.which("pasta") is None:
        return None, ("this mode declares NETWORK, and nothing here can give its commands the "
                      "network without the host's own services: pasta is not installed")
    root = Path(root).resolve()
    # The run's whole .refactory (its record, the fence's log, its state), when the agent
    # could otherwise write it.
    own = confinement.run / ".refactory"
    kept = [str(own)] if keep_record and own.is_dir() and (own == root or root in own.parents) else []
    kept += [path for path in also_keep if ":" not in path]
    # The command gets a /tmp of its own, and what it must still find there is put back
    # read only (``+path`` to the script): refactory's checkout and interpreter, when
    # they are kept under /tmp (a CI clone, a scratch checkout).
    kept += [f"+{path}" for path in _runtime_under_tmp(runtime_root, root)]
    cover = [path for path in (*_socket_files(), *known)
             if not (Path(path) == root or Path(path) in root.parents)]
    script = Path(__file__).with_name("run_shield.sh")
    return ("/bin/bash", str(script), "refactory-shield", kind, launcher, str(os.getuid()),
            str(os.getgid()), ":".join(cover), ":".join(kept),
            "outbound" if network else "none",
            names), ""


def _seatbelt_shield(confinement: Confinement, root: Path, *, known: list[str], names: str,
                     cover_only: bool, keep_record: bool, also_keep: tuple[str, ...],
                     network: bool, writes: tuple[str, ...]) -> tuple[tuple[str, ...] | None, str]:
    """`shield` on macOS: `run_shield.sh`'s ``seatbelt`` arm, with the Seatbelt profile
    (`seatbelt.shield_profile`) where the other arms take the Landlock launcher, and the
    same eleven arguments otherwise.

    Covered: the credential paths, the person's keychain files (``~/Library/Keychains``)
    and the socket files, less the folder the command works in and those holding it. The
    cover alone (``cover_only``: a hand-written mode's agent, `agent_cover`) writes what
    DSH's own profile lets it write -- its workspace and DSH's temporary folder, which the
    script gives the profile, and the shared /tmp, named here -- and keeps the host's IP
    network. Otherwise the command writes the folder it works in, ``writes`` (package
    code's declared folders) and the run's own temporary folder (`agent_tmp`), which a
    built mode's agent keeps between its commands -- never the account's shared temporary
    folder, where macOS's own ``mktemp`` makes what it is given no template for (the
    script steers that to TMPDIR); the run's records are read only, and the network is closed but for NETWORK's outbound, never the
    host's loopback. In every arm unix sockets are reachable only in the folder the command
    works in, the run and the folder the script gives the command's own (``SOCKETS``); the
    cover alone and NETWORK's outbound also reach macOS's name service, which the closed
    network (``none``) does not.

    The cover is built from the full list (``known``, which `shield` asks of
    `_credential_paths` with ``colons``): a key path with ``:`` in its name (``~/.a:token``)
    is named in the profile like any other. The colon-separated cover the script is handed
    (the eighth argument) leaves such a path out, as it cannot carry it; the ``seatbelt``
    arm does not read that argument, the profile alone covers. None, and why, when a path
    cannot be named in a profile at all (a ``"``, a backslash or an unprintable character
    in it, `seatbelt.sbpl`): the shield is refused rather than that key left readable."""
    from refactory_dsh import seatbelt

    root = Path(root).resolve()
    keychains = [str(home / "Library" / "Keychains") for home in _homes()]
    sockets = [path for path in _socket_files() if os.path.lexists(path)]
    cover = [path for path in dict.fromkeys((*sockets, *known, *keychains))
             if os.path.lexists(path)
             and not (Path(path) == root or Path(path) in root.parents)]
    if cover_only:
        kept: list[str] = []
        word = "asis"
        allowed: tuple[str, ...] = (os.path.realpath("/tmp"),)
    else:
        own = confinement.run / ".refactory"
        kept = [str(own)] if keep_record and own.is_dir() and (own == root or root in own.parents) else []
        kept += list(also_keep)
        word = "outbound" if network else "none"
        # Named whether or not it is there yet: the agent's environment makes it
        # (`Confinement.environment`), and the profile names where it will be.
        allowed = (*(str(path) for path in writes), os.path.realpath(agent_tmp(confinement.run)))
    try:
        profile = seatbelt.shield_profile(cover=cover, kept=kept, writes=allowed, network=word,
                                          sockets=(str(confinement.run.resolve()),))
    except seatbelt.SeatbeltError as exc:
        return None, str(exc)
    script = Path(__file__).with_name("run_shield.sh")
    return ("/bin/bash", str(script), "refactory-shield", "seatbelt", profile, str(os.getuid()),
            str(os.getgid()), ":".join(path for path in cover if ":" not in path),
            ":".join(path for path in kept if ":" not in path), word, names), ""


def private_tmp(runner: tuple[str, ...]) -> bool:
    """Whether a process behind the shield ``runner`` has a /tmp of its own (bubblewrap,
    and Landlock with namespaces), where its temporary files go, a path short enough for a
    socket's. Not under the Landlock-only arm, which keeps the run's, nor under Seatbelt,
    whose arm gives package code a short folder of its own (`run_shield.sh`)."""
    return runner[runner.index("refactory-shield") + 1] not in ("landlock-restrict", "seatbelt")


def leads_group(argv: list[str] | tuple[str, ...]) -> bool:
    """Whether a command that ``argv`` starts behind the shield must lead a process group
    (a session) of its own: under the ``seatbelt`` arm, whose runner starts the command as
    its background job and stops what it leaves in that group (`run_shield.sh`), and which
    ends with its starter as bubblewrap's ``--die-with-parent`` does.

    The other arms stay in their starter's group, so a stop or a kill sent to that group
    reaches them, as before macOS had a shield. Not every one is a chain of execs (the
    Landlock-only arm starts its launcher as a background job, the Landlock arm forks
    under ``unshare``), and none of those ends with its starter, so a group of their own
    would outlive a starter that was killed outright."""
    words = list(argv)
    at = words.index("refactory-shield") if "refactory-shield" in words else -1
    return 0 <= at < len(words) - 1 and words[at + 1] == "seatbelt"


def denial_signatures(runner: tuple[str, ...]) -> list[str]:
    """What DSH reads, in a failed command's errors, as the runner ``runner`` denying it a
    file effect, besides what it reads so for every runner of its own (bubblewrap's
    "read-only file system", Landlock's "permission denied"): Seatbelt's "operation not
    permitted", under the ``seatbelt`` arm. DSH's sandbox provider takes them as
    ``runnerDenialSignatures`` (refactory's patch of ``@deepseek-ai/dsh-sandbox-local``),
    so a denial under Seatbelt is still marked as the sandbox's (``[sandbox: file access
    denied ...]``) and recorded by the run's fence."""
    if "refactory-shield" in runner and runner[runner.index("refactory-shield") + 1] == "seatbelt":
        return ["operation not permitted"]
    return []


def failure_signatures(runner: tuple[str, ...]) -> list[str]:
    """What DSH reads as the runner ``runner`` failing, not the command: the shield's own
    refusal, and under Seatbelt sandbox-exec's, when the profile will not apply."""
    found = [SHIELD_FAILURE]
    if "refactory-shield" in runner and runner[runner.index("refactory-shield") + 1] == "seatbelt":
        found.append("sandbox-exec: ")
    return found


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


# ── every other agent: the cover alone ───────────────────────────────────────

def agent_refusal(root: Path, why: str) -> str:
    from refactory_dsh.workspace import UNCONFINED_OPT_IN

    return (f"refactory did not start this agent: its commands could read your keys, and "
            f"nothing on this machine can cover them while it works in {root} ({why}). "
            f"{_remedy(why)}; or set {UNCONFINED_OPT_IN[0]}={UNCONFINED_OPT_IN[1]} to let it run "
            "with your account's full access")


def covers_agents(route: dict[str, Any]) -> bool:
    """Whether an agent on ``route`` gets the cover for its commands (`agent_cover`): the
    dsh backend in ``skip`` mode, on Linux or macOS, unless the person opted out."""
    return (_shielded_platform() and not _opted_out()
            and (route.get("worker_backend") or "dsh") == "dsh"
            and (route.get("permission_mode") or "skip") == "skip")


def agent_cover(route: dict[str, Any], runtime_root: Path | None, root: Path, *,
                dsh_home: Path | None = None) -> tuple[str, ...] | None:
    """The runner for the commands of an agent that works in ``root`` under DSH's sandbox
    policy in a run that is not a confined one (a hand-written mode's: create's builder and
    reviewers, design's, edit's): `run_shield.sh` with the cover alone. The person's
    credentials (`_credential_paths`, and the DSH homes this call uses) read empty to its
    shell, and the variables that could carry one are dropped from its environment
    (`run_shield.sh`'s ``dropped``, the rule `sandbox.is_credential_name` mirrors); its
    writes, its network and its /tmp are what DSH's policy for its workspace already made
    them: on macOS, where the runner replaces DSH's own Seatbelt profile, the shield's
    profile gives it the same writes (its workspace, the shared /tmp and DSH's temporary
    folder) and closes every unix socket but its own (in its workspace, and in the folder
    of its own inside DSH's temporary folder that its TMPDIR names).

    None where it does not apply: no shield on this platform, another worker backend or
    permission mode (it brings its own sandbox settings), or the person opted out. Raises
    `ConfinementRefused` when nothing here can cover them."""
    if not covers_agents(route):
        return None
    from refactory_dsh import dsh_profile
    from refactory_dsh.workspace import confinement as runner_for

    root = Path(root).resolve()
    kind, why = runner_for(route, runtime_root)
    runner = None
    if kind:
        # Its shell keeps the DSH home it was told (a workspace's own); every other variable
        # that could carry a credential is dropped, as for a built mode's agent.
        runner, why = shield(kind, runtime_root, Confinement(run=root, package="", by=""), root,
                             cover_only=True, granted=_DSH_GRANT,
                             also_cover=(dsh_profile.dsh_home(dsh_home), dsh_profile.model_home(dsh_home)))
    if runner is None:
        raise ConfinementRefused(agent_refusal(root, why))
    return runner


# ── a package's own code (its ops, and create's smoke of it) ─────────────────

def _runtime_under_tmp(runtime_root: Path | None, root: Path) -> list[str]:
    """What a confined command needs of refactory itself that lies under ``/tmp``: the
    checkout (its DSH runtime, its tools), the package's source, the virtual environment
    and the interpreter it points to. A shield that gives a command its own /tmp puts
    these back, read only; none when refactory is kept anywhere else, where the command
    reads it as it is. Not ``root`` (the folder the command works in) or anything in it."""
    from refactory_dsh.paths import dsh_root

    # The paths checked are resolved, and so is /tmp (macOS's is /private/tmp).
    tmps = {Path("/tmp"), Path("/tmp").resolve()}
    found: set[Path] = set()
    for path in (runtime_root or dsh_root(), Path(__file__).resolve().parents[1],
                 sys.prefix, sys.base_prefix, sys.exec_prefix, os.path.realpath(sys.executable)):
        try:
            real = Path(path).expanduser().resolve()
        except (OSError, RuntimeError):
            continue
        if tmps & set(real.parents) and real.exists() and real != root and root not in real.parents \
                and ":" not in str(real):
            found.add(real)
    # Outermost first, and nothing named twice: a folder inside one already put back.
    kept: list[Path] = []
    for real in sorted(found, key=lambda path: (len(path.parts), str(path))):
        if not any(other in real.parents for other in kept):
            kept.append(real)
    return [str(path) for path in kept]


def _code_reads() -> list[Path]:
    """What a process running a package's code must still read: this interpreter and
    everything on its path (refactory, the package, its libraries), the packages' own
    folders, the built package environments and the project. Only those under ``/tmp``
    need naming (`code_shield`): the shield leaves the rest of the machine readable."""
    import sys

    from refactory_dsh import package_env
    from refactory_dsh.paths import project_for_nodes

    found = [Path(sys.prefix), Path(sys.base_prefix), Path(sys.exec_prefix), Path.cwd(),
             Path(__file__).resolve().parents[1], package_env.envs_root(),
             *(Path(entry) for entry in sys.path if entry)]
    packages = sys.modules.get(package_env.ROOT_PACKAGE)
    found += [Path(entry) for entry in getattr(packages, "__path__", ())]
    found += [Path(entry) for entry in
              os.environ.get("_REFACTORY_WORKSPACE_PATHS", "").split(os.pathsep) if entry]
    try:
        found.append(Path(os.environ.get("REFACTORY_PROJECT") or project_for_nodes()))
    except (OSError, ValueError, RuntimeError):
        pass
    return found


def code_shield(confinement: Confinement, *, reads: tuple[Path | str, ...] = (),
                writes: tuple[Path | str, ...] = (),
                granted: tuple[str, ...] = (),
                make: tuple[Path | str, ...] = (),
                keep_records: bool = False) -> tuple[tuple[str, ...] | None, str]:
    """The command prefix that runs a process of a confined run's package code behind the
    shield agents' commands get (`shield`, `run_shield.sh`): the person's credentials
    covered, credential variables dropped, a /tmp, /proc and network of its own, and
    writes only in the run folder and ``writes``. Or None and why nothing here can.

    The code may read the rest of the machine as before; ``reads`` (and `_code_reads`)
    name what it needs from the shared ``/tmp``, which it otherwise does not see. The
    run's ``.refactory`` stays writable: a step keeps the run's books there.

    On macOS the same prefix runs it under Seatbelt (`run_shield.sh`'s ``seatbelt`` arm):
    the profile names the run and the folders it may write, and the code gets a temporary
    folder of its own for each process instead of a /tmp of its own.
    """
    if not _shielded_platform():
        return None, f"no shield for package code on {sys.platform}"
    from refactory_dsh.paths import dsh_root
    from refactory_dsh.workspace import _sandbox_runner

    kind, why = _sandbox_runner(str(Path(dsh_root()).expanduser().resolve()))
    if not kind:
        return None, why
    run = confinement.run.resolve()
    # A step keeps the run's books in ``.refactory`` (its facts' lock, its visit count), so
    # the folder stays writable; the records that decide trust there are read only for it
    # (``keep_records``: one step of a run, not a smoke that is the whole run).
    kept = tuple(str(path) for path in _records(run)[1] if path.exists()) if keep_records else ()
    # The folders besides the run it may write, for a runner that takes them in its own
    # profile (Seatbelt's): ``make`` ones too, which are made below once it is shielded.
    declared = tuple(dict.fromkeys([*(os.path.realpath(path) for path in make),
                                    *(os.path.realpath(path) for path in writes if os.path.exists(path))]))
    runner, why = shield(kind, None, confinement, run, granted=granted, keep_record=False,
                         also_keep=kept, writes=declared)
    if runner is None:
        return None, why
    profile = ["--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--unshare-pid",
               "--die-with-parent", "--tmpfs", "/tmp"]
    tmp = Path("/tmp")
    kept: dict[str, list[str]] = {"--ro-bind": [], "--bind": []}

    def named(paths: Any, flag: str) -> None:
        seen: list[Path] = []
        for path in paths:
            try:
                real = Path(path).resolve()
            except (OSError, RuntimeError):
                continue
            if real in seen or real == run or run in real.parents or not real.exists():
                continue
            if flag == "--ro-bind" and tmp not in real.parents:
                continue
            seen.append(real)
        for real in sorted(seen, key=lambda found: len(found.parts)):
            if ":" not in str(real):
                profile.extend((flag, str(real), str(real)))
                kept[flag].append(str(real))

    # The Landlock launcher too, when it is the runner (the script's fifth argument, which
    # under Seatbelt is its profile).
    launcher = ([Path(runner[4]).parent] if runner[3] in ("landlock", "landlock-restrict")
                and runner[4] != "-" else [])
    named((*_code_reads(), *reads, *launcher), "--ro-bind")
    # ``make``: folders the step may write that need not exist yet (a declared memory's).
    # Any other writable folder is bound only if it is there: making one would put an
    # empty folder where a run is about to create its worktree.
    for path in make:
        try:
            Path(path).mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    named((*make, *writes), "--bind")
    # The run folder last: `run_shield.sh` takes the last --bind as the folder to work in.
    profile += ["--bind", str(run), str(run)]
    # The same two lists for the Landlock arms, which take no profile (`run_shield.sh`).
    env = ("/usr/bin/env", f"{SHIELD_READS_ENV}={':'.join(kept['--ro-bind'])}",
           f"{SHIELD_WRITES_ENV}={':'.join(kept['--bind'])}")
    return (*env, *runner, *profile, "--"), why


#: What each record that decides a run's trust says that a step must not change. The
#: other fields move while the run goes on (the shield an agent's call recorded, a
#: worktree's last commit), and are no step's to decide anything with.
_DECIDING = {"confine": ("package", "by", "run", "allow", "network", "granted_secrets"),
             "package-env": ("package", "env")}


def _records(run: Path) -> tuple[dict[Path, tuple[str, ...]], list[Path]]:
    """``(deciding, kept)`` for a run: the records in its ``.refactory`` that decide how
    its steps are trusted, shielded and where they may write (its confinement record, the
    environment recorded for its agents, the worktree it may write), each with the fields
    that decide (`_DECIDING`); and everything there the shield makes read only for a step
    (those, the fence's log and the run's markers)."""
    from refactory_dsh import package_env
    from refactory_dsh.invocations import WORKTREE_RECORD

    run = Path(run)
    deciding = {run / RECORD: _DECIDING["confine"],
                run / package_env.RUN_RECORD: _DECIDING["package-env"]}
    return deciding, [*deciding, run / FOLDER, *(run / ".refactory" / name for name in RUN_MARKERS)]


def _deciding(path: Path, fields: tuple[str, ...]) -> Any:
    """What ``path`` decides: its deciding fields, None when it is not there."""
    if not path.is_file():
        return None
    found = _read(path)
    return {name: found.get(name) for name in fields}


def records_before(run: Path) -> dict[str, tuple[Any, bytes | None]]:
    """The run's deciding records before a shielded step: what each decides, and its bytes."""
    found: dict[str, tuple[Any, bytes | None]] = {}
    for path, fields in _records(run)[0].items():
        try:
            found[str(path)] = (_deciding(path, fields), path.read_bytes() if path.is_file() else None)
        except OSError:
            found[str(path)] = (None, None)
    return found


def records_restored(run: Path, before: dict[str, tuple[Any, bytes | None]]) -> list[str]:
    """Put back every deciding record a shielded step changed, removed or made, and name
    them. The shield makes the ones that exist read only for the step (`code_shield`);
    this catches one it made where there was none, and the Landlock-only arm, which can
    make nothing read only inside a folder the step writes."""
    changed: list[str] = []
    fields = {str(path): names for path, names in _records(run)[0].items()}
    for text, (decided, was) in before.items():
        path = Path(text)
        if _deciding(path, fields.get(text, ())) == decided:
            continue
        changed.append(path.name)
        try:
            if was is None:
                path.unlink(missing_ok=True)
            else:
                path.write_bytes(was)
        except OSError:
            pass
    return changed


def tampered(step: str, changed: list[str]) -> str:
    return (f"step {step!r} changed the run's own record ({', '.join(changed)}), which decides "
            "how the run's steps are shielded and where they may write; it was put back, and "
            "the step is failed: a step writes its declared files, never the run's records")


def also_write(path: Path | str) -> None:
    """Let shielded package code of this process, and of the processes it starts, write
    ``path`` too (`ALSO_WRITES_ENV`): a folder one of refactory's own checks reads back
    (a platform case's marker)."""
    known = [entry for entry in os.environ.get(ALSO_WRITES_ENV, "").split(os.pathsep) if entry]
    if str(path) not in known:
        os.environ[ALSO_WRITES_ENV] = os.pathsep.join([*known, str(path)])


def _worktree_of(run: Path) -> tuple[list[Path], list[Path]]:
    """``(reads, writes)`` for the worktree a run works in (its record,
    `invocations.WORKTREE_RECORD`): a mode that changes a repository does it there, outside
    its run folder, so its steps write the worktree and read the repository it belongs to
    (git reads its objects there)."""
    from refactory_dsh.invocations import WORKTREE_RECORD

    found = _read(Path(run) / WORKTREE_RECORD)
    path, target = found.get("path"), found.get("target")
    reads = [Path(target)] if isinstance(target, str) and target else []
    if not (isinstance(path, str) and path):
        return reads, []
    # The record is the run's steps' own to write, so it earns a writable folder only
    # where refactory keeps runs' worktrees (its home) or inside the run itself: a record
    # naming any other folder (the person's home, say) grants nothing.
    place, home = Path(path).resolve(), (inputs_store().parent / "worktrees").resolve()
    here = Path(run).resolve()
    if not (home in place.parents or here in place.parents):
        return reads, []
    # Where its git data really is (a worktree's ``.git`` is a file that says).
    try:
        said = (Path(path) / ".git").read_text().strip()
    except OSError:
        said = ""
    if said.startswith("gitdir:"):
        gitdir = (Path(path) / said.partition(":")[2].strip()).resolve()
        reads += [gitdir, *(parent for parent in gitdir.parents if parent.name == ".git")]
    return reads, [Path(path)]


def code_runner(workdir: Path | str, *, reads: tuple[Path | str, ...] = (),
                writes: tuple[Path | str, ...] = (),
                target: str = "",
                package: Path | None = None) -> tuple[tuple[str, ...], dict[str, str]] | None:
    """How a process of package code starts in the run ``workdir`` is (or lies in): the
    shield's command prefix (`code_shield`) and the environment to add; or None when it
    starts as it always did: the run is not a confined one, this platform has no shield
    (`_shielded_platform`), the process is already behind the shield (`SHIELDED_ENV`), or
    the person opted out (``workspace.UNCONFINED_OPT_IN``). ``target`` (a step's
    ``module:function``) also
    shields a step of a model-written package in a run nobody marked; ``package`` is that
    package's folder where the caller already knows it (a Task's, `task_package`). Raises
    `ConfinementRefused` when nothing here can shield it: package code never runs
    unconfined by default. Besides the run it may write the run's worktree and what
    `also_write` named.
    """
    if not _shielded_platform() or os.environ.get(SHIELDED_ENV) == "1" or _opted_out():
        return None
    confinement = find(workdir)
    if confinement is None and target:
        # A step of a package a model wrote is shielded wherever it runs, in a run that was
        # never marked too (a graph executed directly, a node command started by itself).
        from refactory_dsh import package_env, shielded_package

        root = package or package_env.package_dir_for(target)
        if shielded_package.wanted(root):
            confinement = Confinement(run=Path(workdir).resolve(), package=Path(root).name,
                                      by=ORIGIN, network=approved_network(root))
    if confinement is None:
        return None
    from refactory_dsh.secrets import GRANTED_ENV

    tree_reads, tree_writes = _worktree_of(confinement.run)
    reads = (*reads, *tree_reads)
    # A mode that changes a repository makes its run's worktree from its own first step
    # (`repo_change.prepare`), where refactory keeps every run's: that folder is a step's to
    # write, on a person's machine as in a test whose home is under /tmp.
    make = (*writes, inputs_store().parent / "worktrees") if target else writes
    writes = (*tree_writes,
              *(entry for entry in os.environ.get(ALSO_WRITES_ENV, "").split(os.pathsep) if entry))

    granted = tuple(dict.fromkeys((*confinement.granted_secrets,
                                   *(n for n in os.environ.get(GRANTED_ENV, "").split(":") if n),
                                   GRANTED_ENV)))
    # A run under a budget keeps its books in a ledger its steps write too (`budgets`); a
    # smoke's is the ledger of the run that started it, outside its own folder.
    from refactory_dsh.budgets import ENV_LEDGER

    ledger = os.environ.get(ENV_LEDGER)
    if ledger:
        writes = (*writes, Path(ledger).parent)
    runner, why = code_shield(confinement, reads=reads, writes=writes, granted=granted, make=make,
                              keep_records=bool(target))
    if runner is None:
        raise ConfinementRefused(refusal(confinement, why))
    env = {name: value for name, value in confinement.environment().items() if value is not None}
    if private_tmp(runner):
        # The process has a /tmp of its own: its temporary files go there, where a path is
        # short enough for a socket (multiprocessing's), not deep in the run folder. Under
        # Seatbelt the shield's arm gives it a short folder of its own instead.
        env.update(dict.fromkeys(("TMPDIR", "TMP", "TEMP"), "/tmp"))
    env[SHIELDED_ENV] = "1"
    return runner, env


def named_paths(values: Any) -> tuple[Path, ...]:
    """The existing absolute paths among a run's knob values: what a step was pointed at,
    which the shield keeps readable when it lies in the shared /tmp (`code_shield`)."""
    found = []
    for value in (values or {}).values() if isinstance(values, dict) else ():
        if isinstance(value, str) and value.startswith("/") and "\n" not in value and len(value) < 4096:
            try:
                if os.path.exists(value):
                    found.append(Path(value))
            except (OSError, ValueError):
                pass
    return tuple(found)


def is_package_code(target: str) -> bool:
    """Whether a step's ``module:function`` target is a package's code (under
    ``refactory_packages``), not refactory's own."""
    from refactory_dsh.package_env import ROOT_PACKAGE

    module = target.partition(":")[0] if ":" in target else target.rpartition(".")[0]
    return module.split(".")[0] == ROOT_PACKAGE


def task_package(ref: str, workdir: Path | str | None = None) -> Path | None:
    """The folder of the model-written package (`shielded_package.wanted`) a Task
    reference's code is in, or None: the package of its module (``module:Class``), or the
    one a task card lies in (a card runs the scorer file beside it). Such a Task's hooks
    are package code like the package's steps: a data node's item commands run them
    behind the shield (`items.main`). None for any other Task (refactory's, a shipped
    package's, the person's own package's or module's), and wherever nothing loads behind the
    shield (`shielded_package.wanted`: no shield here, already shielded, opted out). Nothing
    is imported to find out."""
    from refactory_dsh import package_env, shielded_package

    ref = (ref or "").strip()
    if not ref:
        return None
    if ref.endswith(".toml"):
        # As `task.load_task` finds the card: relative to the run, else to where it runs.
        card = Path(ref)
        if not card.is_absolute():
            card = (Path(workdir) if workdir is not None else Path.cwd()) / card
        try:
            card = card.resolve()
        except (OSError, RuntimeError):
            return None
        for folder in card.parents:
            if (folder / "__init__.py").exists() and shielded_package.wanted(folder):
                return folder
        return None
    if ":" not in ref:
        return None
    root = package_env.package_dir_for(ref)
    return Path(root) if shielded_package.wanted(root) else None


def apply(confinement: Confinement, *, route: dict[str, Any], runtime_root: Path | None,
          workdir: Path, cwd: Path | None, confine: bool,
          env: dict[str, str | None] | None, sealed: bool = False,
          dsh_home: Path | None = None,
          api_key_env: str | None = None) -> Call:
    """How one model call of a confined run works: in ``workdir`` (the run or a pass of it)
    unless a workspace gives ``cwd``, confined there, with the run's temporary folder and
    caches, behind the run fence.

    Each command it runs goes through the shield (`shield`), unless it is a sealed step,
    whose seal does more. Where nothing can shield it on a platform with the shield
    (`_shielded_platform`: Linux, macOS) the call is refused (`ConfinementRefused`) unless
    ``workspace.UNCONFINED_OPT_IN`` is set. On another platform, or on a worker backend
    that brings its own sandbox settings, it runs with full access, said in a one-line
    warning.
    """
    from refactory_dsh import target_guard
    from refactory_dsh.workspace import confinement as runner_for

    in_run = cwd is None
    where = Path(workdir) if cwd is None else Path(cwd)
    # An item-pass agent's sandbox roots writable access at the pass directory.
    # The run's shared cache (<run>/.agent/cache) is outside that root and
    # read-only.  Redirect caches into the pass so builds can write them.
    # Clone/workspace agents already set their own caches (clones.agent_environment),
    # so this is strictly for item passes; the caller's env overlays it last.
    from refactory_dsh.items import PASS_MARKER

    pass_redirect: dict[str, str | None] = {}
    if not in_run and (where / PASS_MARKER).exists():
        ws_tmp = where / AGENT / "tmp"
        ws_cache = where / AGENT / "cache"
        for folder in (ws_tmp, ws_cache):
            folder.mkdir(parents=True, exist_ok=True)
        pass_redirect = {
            "TMPDIR": str(ws_tmp), "TMP": str(ws_tmp), "TEMP": str(ws_tmp),
            "XDG_CACHE_HOME": str(ws_cache),
            "UV_CACHE_DIR": str(ws_cache / "uv"),
            "PIP_CACHE_DIR": str(ws_cache / "pip"),
            "npm_config_cache": str(ws_cache / "npm"),
            "npm_config_store_dir": str(ws_cache / "pnpm-store"),
            **_jvm_environment(ws_tmp, ws_cache),
        }
    merged: dict[str, str | None] = {**confinement.environment(), **pass_redirect, **(env or {})}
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
    # A provider that needs no key gets the settings it reads instead, kept out of the
    # agent's commands as its key would be. A credentials file one of them names is
    # covered too: found in a file, not in this process's environment, it is not
    # otherwise known to the shield (`_named_by_environment`).
    from refactory_dsh.sandbox import names_a_credential_file

    settings = provider_settings(str(route.get("provider") or ""), dsh_home=dsh_home)
    setting_files = tuple(value for name, value in settings.items() if names_a_credential_file(name))
    merged.update(settings)
    api_grant = (*api_grant, *settings)
    existing_granted.extend(name for name in settings if name not in existing_granted)
    merged[GRANTED_ENV] = ":".join(existing_granted)
    kind, why = runner_for(route, runtime_root)
    if in_run:
        confine = bool(kind)
    elif not confine:
        why = "its workspace could not be confined"
    shielded: tuple[str, ...] | None = None
    shield_method = "seal" if sealed else ""
    if confine and not sealed:
        # The DSH homes this call really uses are covered whatever the environment says:
        # the agent's commands get the run's own copy of them, without credentials.
        from refactory_dsh import dsh_profile

        shielded, why = shield(kind, runtime_root, confinement, where,
                               granted=(*confinement.granted_secrets, *_DSH_GRANT, GRANTED_ENV),
                               drop=api_grant,
                               also_cover=(dsh_profile.dsh_home(dsh_home), dsh_profile.model_home(dsh_home),
                                           *setting_files))
        confine = shielded is not None
        shield_method = shielded[3] if shielded is not None and len(shielded) > 3 else ""
    if not confine:
        shield_method = ""
        if not _opted_out():
            if (_shielded_platform() and (route.get("worker_backend") or "dsh") == "dsh"
                    and (route.get("permission_mode") or "skip") == "skip"):
                # DSH's own runner is the one that would confine it, and cannot here: refused,
                # as its package's code is (`code_runner`). Another backend brings its own
                # sandbox settings and goes on, said below.
                raise ConfinementRefused(refusal(confinement, why))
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
            "secrets": secret_paths(Path(run)),
            "networkHint": "" if network else NETWORK_HINT}


def secret_paths(root: Path, *, dsh_home: Path | None = None) -> list[str]:
    """The credential paths an agent that works in ``root`` is kept from, by its shell's
    cover and by its file tools' guard alike: `_credential_paths` and the DSH homes in
    use, less any that is ``root`` or holds it. The guard is given a list, so a path with
    ``:`` in its name is in it too."""
    from refactory_dsh import dsh_profile

    root = Path(root).resolve()
    known = _credential_paths(colons=True)
    for home in (dsh_profile.dsh_home(dsh_home), dsh_profile.model_home(dsh_home)):
        text = str(home).rstrip("/")
        if text and text not in known and os.path.exists(text):
            known.append(text)
    return [path for path in known if not (Path(path) == root or Path(path) in root.parents)]


def tools_cover(route: dict[str, Any], root: Path, *, dsh_home: Path | None = None) -> dict[str, Any] | None:
    """The settings of the guard an agent's file tools get in a run that is not a confined
    one (`run_fence_plugin.mjs` with ``secretsOnly``): `secret_paths` refused to ``read``,
    ``glob``, ``grep``, ``write`` and ``edit``, which DSH runs in its own process where no
    shield reaches. Every agent on the dsh backend on Linux or macOS, whatever its sandbox
    policy; None on another platform or backend, or with the person's opt-out."""
    if not _shielded_platform() or _opted_out() or (route.get("worker_backend") or "dsh") != "dsh":
        return None
    root = Path(root).resolve()
    return {"run": str(root), "secrets": secret_paths(root, dsh_home=dsh_home), "secretsOnly": True}
