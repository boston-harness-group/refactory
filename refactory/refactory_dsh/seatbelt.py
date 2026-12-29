"""macOS's Seatbelt: what every Seatbelt profile refactory writes shares, and the shield's.

Three things run under Seatbelt on macOS: a code step (`snippet._seatbelt_profile`), a
sealed command (`seal.mac_profile`), both deny-by-default, and the shield in front of a
built mode's agents' commands, a hand-written mode's agents' commands and a built
package's own code (`run_confine.shield`, `run_shield.sh`'s ``seatbelt`` arm), which is
allow-by-default with what it closes named (`shield_profile`). They name paths the same
way (`sbpl`), keep other processes out the same way (`PROCESS_INFO_SELF`,
`SIGNAL_SAME_SANDBOX`) and run the same program (`SANDBOX_EXEC`).

The shield's profile is written here, once, in Python; `run_shield.sh` only applies the
text it is given, with the folder the command works in (``WORK``), its temporary folder
(``TMP``) and the folder its own unix sockets go in (``SOCKETS``) as parameters, so the
text is the same for every command of an agent.
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from collections.abc import Iterable

#: The Seatbelt runner: the system's own, never one found on PATH.
SANDBOX_EXEC = "/usr/bin/sandbox-exec"

#: Other processes' information is not the default's to give: without this a command
#: reads another process's arguments and environment (KERN_PROCARGS2, the DSH worker's
#: model key among them) and lists every process.
PROCESS_INFO_SELF = "(deny process-info*)\n(allow process-info* (target self))\n"
#: Another process's arguments and environment by ``sysctl`` (KERN_PROCARGS, KERN_PROCARGS2)
#: are closed by name as well, whatever the process-info rules cover: a key a command's
#: runner drops is still in the environment that runner was started with.
PROCARGS_HIDDEN = '(deny sysctl-read (sysctl-name-prefix "kern.procargs"))\n'
#: What would start a program outside the profile on a command's behalf: a launchd job
#: (``launchctl submit``), LaunchServices (``open``) and Apple events (``osascript``).
#: ``open`` reaches LaunchServices, and an Apple event its target app, over mach services
#: that ``lsopen`` and ``appleevent-send`` do not hold (``open -R`` is taken under them
#: alone): those services are closed by name.
LAUNCH_SERVICES = ("com.apple.coreservices.launchservicesd", "com.apple.coreservices.appleevents",
                   "com.apple.lsd.open")
LAUNCHERS_CLOSED = ("(deny job-creation)\n(deny lsopen)\n(deny appleevent-send)\n"
                    "(deny mach-lookup " + " ".join(f'(global-name "{name}")' for name in LAUNCH_SERVICES)
                    + ")\n")
#: A command may signal what it started, and nothing else.
SIGNAL_SAME_SANDBOX = "(allow signal (target same-sandbox))\n"

#: The network words `run_shield.sh` takes: no network but unix sockets in the run;
#: outbound IP but never the host's loopback; or the host's network as DSH leaves it.
NETWORKS = ("none", "outbound", "asis")
#: macOS's name service socket: names resolve for a command with the network.
NAME_SERVICE = "/private/var/run/mDNSResponder"


class SeatbeltError(RuntimeError):
    """A Seatbelt profile cannot name a path it must; the message says which."""


def sbpl(path: str, error: type[Exception] = SeatbeltError) -> str:
    """``path`` as a Seatbelt string literal; a path a literal cannot hold plainly is
    refused with ``error``, never left out."""
    if any(ch in path for ch in ('"', "\\")) or not path.isprintable() or not path.startswith("/"):
        raise error(f"the sandbox cannot name the path {path!r}")
    return f'"{path}"'


def ancestors(path: str) -> list[str]:
    """Every directory above ``path``, ``/`` excluded."""
    found = []
    parent = os.path.dirname(path)
    while parent not in ("/", ""):
        found.append(parent)
        parent = os.path.dirname(parent)
    return found


def _forms(paths: Iterable[str]) -> list[str]:
    """Each path by its real location -- a folder as everything under it, a file by
    itself -- and by the name it was given too (a link's own name). Seatbelt matches what
    a path leads to, so the real location is the one that holds."""
    found: list[str] = []
    for path in paths:
        if not path:
            continue
        real = os.path.realpath(path)
        forms = [f"(literal {sbpl(path)})"] if path != real else []
        forms.append(f"(subpath {sbpl(real)})" if os.path.isdir(real) else f"(literal {sbpl(real)})")
        found += [form for form in forms if form not in found]
    return found


#: Where macOS keeps what /Users, /private, /Library and the rest of the data volume
#: hold; each is reached by that name too (a firmlink, not a symlink: ``realpath`` keeps
#: the short name).
DATA_VOLUME = "/System/Volumes/Data"
#: What a regular expression in a profile reads as other than itself.
_REGEX_SPECIAL = set(".^$*+?()[]{}|")


def spelled(text: str) -> str:
    """``text`` as a profile's regular expression matches it in any case of its letters,
    what a regular expression reads as other than itself escaped: how `_any_name` names a
    path in a profile. A path's spelling begins with the spelling of each folder above it."""
    return "".join(f"[{ch.lower()}{ch.upper()}]" if ch.isascii() and ch.isalpha()
                   else f"\\{ch}" if ch in _REGEX_SPECIAL else ch for ch in text)


def _any_name(path: str, folder: bool) -> str:
    """A rule matching ``path`` however a command spells it: in any case of its letters
    (the data volume is case-insensitive: ``~/.SSH`` is ``~/.ssh``), and through the data
    volume's own name (`DATA_VOLUME`, in any case too). A folder matches with everything
    under it."""
    sbpl(path)
    return f'(regex #"^({spelled(DATA_VOLUME)})?{spelled(path)}{"(/.*)?" if folder else ""}$")'


def _covered(paths: Iterable[str]) -> list[str]:
    """`_forms`, and each path and its real location by `_any_name` too."""
    found = _forms(paths)
    for path in paths:
        if not path:
            continue
        real = os.path.realpath(path)
        for name in dict.fromkeys((path.rstrip("/") or "/", real)):
            form = _any_name(name, os.path.isdir(real))
            if form not in found:
                found.append(form)
    return found


def _folders(paths: Iterable[str]) -> list[str]:
    """Each folder by its real location, everything under it, whether or not it is there
    yet (a run's temporary folder is made when its agent first runs)."""
    return list(dict.fromkeys(f"(subpath {sbpl(os.path.realpath(path))})" for path in paths if path))


def shield_profile(*, cover: Iterable[str], kept: Iterable[str], writes: Iterable[str],
                   network: str, sockets: Iterable[str]) -> str:
    """The shield's profile (`run_shield.sh`'s ``seatbelt`` arm): allow by default, then,
    each later rule winning over an earlier one:

    - writes only to ``/dev/null``, the terminal, the command's own descriptors, the folder
      it works in (``WORK``), its temporary folder (``TMP``) and ``writes``: never the
      account's shared temporary folder (``/private/var/folders/.../T``), where other
      programs keep what they later read or run (macOS's own ``mktemp`` makes what it is
      given no template for there; `run_shield.sh` steers it to TMPDIR instead);
    - none to ``kept`` (the run's records);
    - unix sockets only in ``WORK``, the folder the command keeps its own in (``SOCKETS``)
      and ``sockets``, by ``network``: ``none``, and no other network; ``outbound``, the
      same and outbound IP and the name service, but never the host's loopback
      (``localhost``) and nothing bound or accepted on IP; ``asis``, the same and IP as
      DSH leaves it;
    - no read, write, hard link or socket connection of anything in ``cover`` (the
      person's credentials and the socket files), by the name given and by where it
      leads, in any case of its letters and through the data volume's own name
      (`_any_name`);
    - no other process's information (nor any process's arguments by ``sysctl``) and no
      signal but to what the command started;
    - nothing started outside the profile on the command's behalf: no launchd job
      (``launchctl submit``, ``launchctl load``), nothing opened through LaunchServices
      (``open``) and no Apple event sent (``osascript``), each of which would run a program
      that holds none of these rules.

    Raises `SeatbeltError` for a path a profile cannot name: the shield is refused rather
    than one of them left open."""
    if network not in NETWORKS:
        raise SeatbeltError(f"unknown network {network!r}")
    writable = " ".join(['(subpath (param "WORK")) (subpath (param "TMP"))', *_folders(writes)])
    reachable = " ".join(['(subpath (param "WORK")) (subpath (param "SOCKETS"))', *_folders(sockets)])
    lines = ["(version 1)", "(allow default)",
             "(deny file-write*)",
             f'(allow file-write* (literal "/dev/null") (literal "/dev/tty") (regex #"^/dev/fd/") {writable})']
    held = _forms(kept)
    if held:
        lines.append(f"(deny file-write* {' '.join(held)})")
    if network == "asis":
        # The host's IP network stays as DSH leaves it; unix sockets do not: every one
        # outside the command's own folders is closed (another program's in the shared
        # temporary folders, a docker or ssh-agent socket anywhere), but the name service.
        lines += ["(deny network-outbound (remote unix-socket))",
                  f"(allow network-bind network-outbound {reachable})",
                  f"(allow network-outbound (literal {sbpl(NAME_SERVICE)}))"]
    else:
        lines += ["(deny network*)",
                  f"(allow network-bind network-outbound {reachable})"]
        if network == "outbound":
            lines += ["(allow network-outbound (remote ip))",
                      # Each family named: ``ip "localhost"`` alone lets a connection to
                      # 127.0.0.1 through (measured on macOS 27), so ``ip4`` (and TCP and
                      # UDP over it) and ``ip6`` are denied each by name too.
                      '(deny network-outbound (remote ip "localhost:*"))',
                      '(deny network-outbound (remote ip4 "localhost:*"))',
                      '(deny network-outbound (remote tcp4 "localhost:*"))',
                      '(deny network-outbound (remote udp4 "localhost:*"))',
                      '(deny network-outbound (remote ip6 "localhost:*"))',
                      f"(allow network-outbound (literal {sbpl(NAME_SERVICE)}))"]
    cover = list(cover)
    covered = _covered(cover)
    if covered:
        lines.append(f"(deny file-read* file-write* file-link network-outbound {' '.join(covered)})")
    lines += [LAUNCHERS_CLOSED.rstrip("\n")]
    return ("\n".join(lines) + "\n" + PROCARGS_HIDDEN + PROCESS_INFO_SELF
            # What the command itself started: a build tool that watches its own children.
            + "(allow process-info* (target same-sandbox))\n"
            + "(deny signal)\n" + SIGNAL_SAME_SANDBOX)


def probe() -> tuple[bool, str]:
    """``(ok, why)``: whether this macOS applies the shield's profile here. Seatbelt cannot
    be applied inside another sandbox (``sandbox_apply: Operation not permitted``), and a
    profile this macOS will not take fails the same way: asked by applying a real one."""
    if not os.access(SANDBOX_EXEC, os.X_OK):
        return False, f"{SANDBOX_EXEC} is not there to run the Seatbelt sandbox"
    with tempfile.TemporaryDirectory(prefix="refactory-seatbelt-") as folder:
        real = os.path.realpath(folder)
        try:
            profile = shield_profile(cover=(), kept=(), writes=(), network="outbound", sockets=())
            done = subprocess.run([SANDBOX_EXEC, "-D", f"WORK={real}", "-D", f"TMP={real}",
                                   "-D", f"SOCKETS={real}", "-p", profile, "/usr/bin/true"],
                                  capture_output=True, text=True, timeout=10)
        except (OSError, subprocess.SubprocessError) as exc:
            return False, f"sandbox-exec cannot apply a profile here: {exc}"
    if done.returncode != 0:
        said = (done.stderr or "").strip() or f"exit {done.returncode}"
        return False, f"sandbox-exec cannot apply a profile here: {said}"
    return True, ""
