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
  bubblewrap ``/tmp`` is the command's own; under Landlock and Seatbelt the host's ``/tmp``
  stays writable, and only ``TMPDIR`` steers a tool away from it (`reach_scan` reports a
  ``/tmp`` path an agent names).

Nothing falls back silently: where nothing can confine the agent (no runner on the
machine, or a worker backend that brings its own settings) the run is refused, in one
sentence that names the opt-in (`workspace.UNCONFINED_OPT_IN`). The network is not cut.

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
#: ``by`` for a run of an authoring mode (create, design, edit and their fast variants):
#: its own agents (strategy, builder, reviewers) are confined the same way a built mode's
#: are, so a builder cannot write into refactory's checkout or the person's home.
AUTHORING = "authoring"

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
                "PYTHONSAFEPATH": "1",
                **dict.fromkeys(SOCKET_ENV)}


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
    """Whether the package in ``root`` was built by create or edit and not promoted: it has
    a ``.origin.json`` whose ``trust`` is not ``trusted``."""
    if root is None:
        return False
    recorded = _origin(root)
    return recorded is not None and recorded.get("trust") != "trusted"


def is_authoring(mode: Any) -> bool:
    """Whether ``mode`` is an authoring mode (create, design, edit or a fast variant):
    its class (or a base) sets ``AUTHORING = True``. No import of a product module."""
    cls = mode if isinstance(mode, type) else type(mode)
    return bool(getattr(cls, "AUTHORING", False))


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
         network: bool = False) -> Path:
    """Record that ``workdir``'s agents are confined to it; ``allow`` are folders inside other
    runs they may still read; ``network`` that its package declares NETWORK."""
    run = Path(workdir).resolve()
    path = run / RECORD
    path.parent.mkdir(parents=True, exist_ok=True)
    (run / FOLDER).mkdir(parents=True, exist_ok=True)
    (run / FOLDER / TOOL_LOG).touch()
    path.write_text(json.dumps({"schema_version": 1, "package": package, "by": by,
                                "run": str(run), "allow": [str(Path(a).resolve()) for a in allow],
                                "network": bool(network)},
                               indent=2) + "\n")
    _remember(run)
    return path


def mark_run(workdir: Path, mode: Any) -> bool:
    """At a run's start, on either runtime: record whether its agents are confined.

    The record is written for a built package's mode and removed for any other, so a
    folder that once held a built mode's run does not confine the next. A record create's
    smoke wrote (`SMOKE`) is kept: the package it builds has no ``.origin.json`` yet.
    An authoring mode (create, design, edit and their fast variants) is always confined:
    its own agents (strategy, builder, reviewers) may not write outside the run.
    Returns whether the run is confined.
    """
    package, root = package_root(mode)
    path = Path(workdir) / RECORD
    if is_built(root):
        found = _read(path) if path.is_file() else {}
        mark(workdir, package=package, by=ORIGIN, allow=tuple(found.get("allow") or ()),
             network=declares_network(root))
        if (_origin(root) or {}).get("trust") == IMPORTED:
            from refactory_dsh import target_guard
            target_guard.warn(f"{package} was added from outside (trust: imported), so its agents run "
                              f"confined to their run folder; to trust it, set \"trust\": \"trusted\" in "
                              f"{root / '.origin.json'} (what sandbox.promote does)")
        return True
    if is_authoring(mode):
        cls = mode if isinstance(mode, type) else type(mode)
        name = getattr(cls, "name", "") or cls.__name__
        mark(workdir, package=name, by=AUTHORING)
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
                               network=found.get("network") is True)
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
    if confinement.by == AUTHORING:
        reason = f"{name} is an authoring mode, so its agents may work only in their run folder"
    else:
        reason = f"{name} was built by create, so its agents may work only in their run folder"
    return (f"{reason} {confinement.run}, and nothing here can confine them ({why}); install "
            "bubblewrap or run where Landlock is enabled, on the dsh worker backend, or set "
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


def shield(kind: str, runtime_root: Path | None, confinement: Confinement,
           root: Path) -> tuple[tuple[str, ...] | None, str]:
    """The command runner for an agent confined to ``root`` under DSH's ``kind`` runner, and
    "" -- or None and why what lies outside the run cannot be closed here.

    `run_shield.sh` gives each command its own /tmp, /run/user, /proc and network (outbound
    through pasta when the package declares NETWORK, never the host's loopback), covers the
    known socket files and the person's credentials, drops credential variables, and makes
    the run's .refactory read only. Under bubblewrap it adds those to bubblewrap's profile;
    under Landlock, which governs none of them, it needs unprivileged user namespaces.
    """
    import sys

    if not sys.platform.startswith("linux"):
        return None, f"no socket shield on {sys.platform}"
    launcher = "-"
    if kind == "landlock":
        if not _user_namespaces():
            return None, ("Landlock cannot stop a command reaching sockets outside the run (tmux's, "
                          "ssh-agent's, docker's), and this machine allows no unprivileged user "
                          "namespace to hide them")
        from refactory_dsh.paths import dsh_root
        from refactory_dsh.workspace import _landlock_launcher

        found = _landlock_launcher(Path(runtime_root or dsh_root()).expanduser().resolve())
        if found is None:
            return None, "DSH's Landlock launcher is not installed"
        launcher = str(found)
    elif kind != "bwrap":
        return None, f"no socket shield for the {kind} runner"
    import shutil

    if confinement.network and shutil.which("pasta") is None:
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
            "outbound" if confinement.network else "none"), ""


_shield_usable: bool | None = None


def check_runner(workdir: Path) -> tuple[str, ...] | None:
    """The shield runner for a check command in a confined run, or None.

    Returns None when the shield cannot actually execute (profile directory missing,
    runner not installed) so check commands fall back to running unshielded.  The
    usability check is cached per process: the shield either works or it does not.
    """
    global _shield_usable
    if _shield_usable is False:
        return None
    confinement = find(workdir)
    if confinement is None:
        return None
    try:
        from refactory_dsh.workspace import confinement as runner_for
        from refactory_dsh.paths import dsh_root

        root = Path(dsh_root()).expanduser().resolve()
        kind, _ = runner_for({"worker_backend": "dsh"}, root)
        if not kind:
            return None
        runner, _ = shield(kind, root, confinement, Path(workdir).resolve())
        if runner is None:
            return None
        if _shield_usable is None:
            import subprocess as _sp
            _shield_usable = _sp.run([*runner, "--", "true"],
                                     capture_output=True, timeout=10).returncode == 0
            if not _shield_usable:
                return None
        return runner
    except Exception:  # noqa: BLE001
        return None


def apply(confinement: Confinement, *, route: dict[str, Any], runtime_root: Path | None,
          workdir: Path, cwd: Path | None, confine: bool,
          env: dict[str, str | None] | None, sealed: bool = False) -> Call:
    """How one model call of a confined run works: in ``workdir`` (the run or a pass of it)
    unless a workspace gives ``cwd``, confined there, with the run's temporary folder and
    caches, behind the run fence.

    Each command it runs goes through the shield (`shield`), unless it is a sealed step,
    whose seal does more. Raises `ConfinementRefused` when nothing can confine it, or nothing
    can keep its commands from the sockets outside the run, unless the person opted out
    (`workspace.UNCONFINED_OPT_IN`): then it runs with full access, said in a warning.
    """
    from refactory_dsh import target_guard
    from refactory_dsh.workspace import confinement as runner_for

    merged: dict[str, str | None] = {**confinement.environment(), **(env or {})}
    in_run = cwd is None
    where = Path(workdir) if cwd is None else Path(cwd)
    kind, why = runner_for(route, runtime_root)
    if in_run:
        confine = bool(kind)
    elif not confine:
        why = "its workspace could not be confined"
    shielded: tuple[str, ...] | None = None
    if confine and not sealed:
        shielded, why = shield(kind, runtime_root, confinement, where)
        confine = shielded is not None
    if not confine:
        if confinement.by == AUTHORING:
            target_guard.warn(f"{confinement.package or 'this authoring mode'}'s agents run "
                              f"without the shield ({why}); the checkout backstop is still active")
        elif not _opted_out():
            raise ConfinementRefused(refusal(confinement, why))
        else:
            target_guard.warn(f"{confinement.package or 'a built mode'}'s agent runs with full access "
                              f"in {where}: confinement is turned off ({why})")
        path = confinement.run / RECORD
        path.write_text(json.dumps({**_read(path), "unconfined": why}, indent=2) + "\n")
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


def fence_config(run: Path) -> dict[str, Any]:
    """The run fence's settings (`run_fence_plugin.mjs`): the run, where it logs, and the
    folders inside other runs it may read (`Confinement.allow`)."""
    found = find(run)
    return {"run": str(Path(run).resolve()), "markers": list(RUN_MARKERS),
            "log": str(Path(run).resolve() / FOLDER / TOOL_LOG),
            "allow": list(found.allow) if found is not None else [],
            "deny": [str(inputs_store())]}


# ── checkout backstop ────────────────────────────────────────────────────────

class CheckoutTampered(RuntimeError):
    """An agent step left changes in a checkout that is not the run's own."""


def _checkout_status(checkout: Path) -> set[str]:
    """The set of porcelain-format lines from ``git status`` in ``checkout``, plus
    hashes of ``.git/hooks`` and ``.git/config`` (which ``git status`` does not cover)."""
    import subprocess

    found: set[str] = set()
    try:
        result = subprocess.run(
            ["git", "-C", str(checkout), "status", "--porcelain",
             "--untracked-files=all"],
            capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return found
    if result.returncode != 0:
        return found
    found = {line for line in result.stdout.splitlines() if line.strip()}
    for name in (".git/hooks", ".git/config"):
        path = checkout / name
        if path.is_file():
            try:
                found.add(f"!! {name}:{path.stat().st_mtime_ns}")
            except OSError:
                pass
        elif path.is_dir():
            try:
                for child in sorted(path.iterdir()):
                    if child.name.endswith(".sample"):
                        continue
                    found.add(f"!! {name}/{child.name}:{child.stat().st_mtime_ns}")
            except OSError:
                pass
    return found


def snapshot_checkouts(workdir: Path) -> dict[str, set[str]]:
    """Take a snapshot of ``git status`` for every refactory checkout, before an agent step.
    Returns a mapping of checkout path to its current status lines."""
    from refactory_dsh.paths import refactory_checkouts

    confinement = find(workdir)
    if confinement is None:
        return {}
    return {str(checkout): _checkout_status(checkout) for checkout in refactory_checkouts(workdir)}


def checkout_backstop(workdir: Path, before: dict[str, set[str]]) -> None:
    """After an agent step of a confined run, verify that no refactory checkout gained new
    changes compared to the ``before`` snapshot. A planted ``sitecustomize.py`` or any
    other file the agent wrote into the checkout is caught here and stops the run.

    Changes that existed before the agent step are ignored — this never flags the
    developer's own uncommitted work.
    """
    confinement = find(workdir)
    if confinement is None:
        return
    run = confinement.run
    for checkout_str, old_lines in before.items():
        checkout = Path(checkout_str).resolve()
        now = _checkout_status(checkout)
        new_lines = now - old_lines
        for line in new_lines:
            path_part = line[3:].split(" -> ")[-1].strip()
            changed = (checkout / path_part).resolve()
            if changed == run or run in changed.parents:
                continue
            if any(p == run for p in changed.parents):
                continue
            if changed in run.parents:
                continue
            raise CheckoutTampered(
                f"an agent of this run wrote {changed} inside refactory's checkout "
                f"({checkout}), which is outside the run folder ({run}); the run is "
                "stopped — this is the kind of escape the confinement exists to prevent"
            )
