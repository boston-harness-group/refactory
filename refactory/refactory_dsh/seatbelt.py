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
#: A command may signal what it started, and nothing else.
SIGNAL_SAME_SANDBOX = "(allow signal (target same-sandbox))\n"

#: The network words `run_shield.sh` takes: no network but unix sockets in the run;
#: outbound IP but never the host's loopback; or the host's network as DSH leaves it.
NETWORKS = ("none", "outbound", "asis")
#: macOS's name service socket: names resolve for a command with the network.
NAME_SERVICE = "/private/var/run/mDNSResponder"
#: The name macOS's own ``mktemp`` gives what it makes without a template: in the
#: account's temporary folder (``_CS_DARWIN_USER_TEMP_DIR``), whatever TMPDIR says.
MKTEMP_NAME = "tmp[.][A-Za-z0-9]+"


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


def _folders(paths: Iterable[str]) -> list[str]:
    """Each folder by its real location, everything under it, whether or not it is there
    yet (a run's temporary folder is made when its agent first runs)."""
    return list(dict.fromkeys(f"(subpath {sbpl(os.path.realpath(path))})" for path in paths if path))


def _regex_path(path: str) -> str:
    """``path`` as the start of a Seatbelt regex: each character a regex treats as special
    in a bracket of its own; a path a regex cannot hold plainly is refused."""
    sbpl(path)
    if any(ch in path for ch in "[]^"):
        raise SeatbeltError(f"the sandbox cannot name the path {path!r}")
    return "".join(ch if ch.isalnum() or ch in "/_-" else f"[{ch}]" for ch in path)


def shield_profile(*, cover: Iterable[str], kept: Iterable[str], writes: Iterable[str],
                   network: str, sockets: Iterable[str], mktemp_in: str = "") -> str:
    """The shield's profile (`run_shield.sh`'s ``seatbelt`` arm): allow by default, then,
    each later rule winning over an earlier one:

    - writes only to ``/dev/null``, the terminal, the command's own descriptors, the folder
      it works in (``WORK``), its temporary folder (``TMP``) and ``writes``; and, in
      ``mktemp_in`` (the account's temporary folder), what macOS's ``mktemp`` makes there
      without a template (`MKTEMP_NAME`), which it makes nowhere else;
    - none to ``kept`` (the run's records);
    - unix sockets only in ``WORK``, the folder the command keeps its own in (``SOCKETS``)
      and ``sockets``, by ``network``: ``none``, and no other network; ``outbound``, the
      same and outbound IP and the name service, but never the host's loopback
      (``localhost``) and nothing bound or accepted on IP; ``asis``, the same and IP as
      DSH leaves it;
    - no read, write or socket connection of anything in ``cover`` (the person's
      credentials and the socket files), by the name given and by where it leads;
    - no other process's information and no signal but to what the command started.

    Raises `SeatbeltError` for a path a profile cannot name: the shield is refused rather
    than one of them left open."""
    if network not in NETWORKS:
        raise SeatbeltError(f"unknown network {network!r}")
    writable = " ".join(['(subpath (param "WORK")) (subpath (param "TMP"))', *_folders(writes)])
    if mktemp_in:
        writable += f' (regex #"^{_regex_path(os.path.realpath(mktemp_in).rstrip("/"))}/{MKTEMP_NAME}(/|$)")'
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
                      '(deny network-outbound (remote ip "localhost:*"))',
                      f"(allow network-outbound (literal {sbpl(NAME_SERVICE)}))"]
    covered = _forms(cover)
    if covered:
        lines.append(f"(deny file-read* file-write* network-outbound {' '.join(covered)})")
    return ("\n".join(lines) + "\n" + PROCESS_INFO_SELF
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
