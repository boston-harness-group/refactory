"""The one command: `refactory`.

    refactory run "an idea" --mode design     describe it; it designs and builds it
    refactory run "an idea" --mode create     build a new package of modes
    refactory run <package>/<mode>            use a mode, with you answering any gate
    refactory optimize <package>/<mode>       search a mode's architecture and knobs
    refactory list                            what this checkout can do
    refactory status|leaderboard|best|adopt … read and keep a run
    refactory package list|smoke|add|…        manage packages of modes
    refactory ui                              the GUI
    refactory doctor                          is this machine ready
    refactory model set|show                  the one model every run uses

Every verb is a thin dispatcher onto the module that already owns it — `console`,
`registry`, `loop`, `interactive`, `create`, `design`, `edit` — so there is one
implementation and this file only decides how a person reaches it. The upstream
project's shape is the model: one `run` command whose `--mode` picks what is built,
because "describe what you want" is the use case, and everything else is plumbing.

    uv run refactory run "a mode that drafts a haiku and checks the syllables" --mode create
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterator

from refactory_dsh.paths import REPO_ROOT, node_bin, venv_bin
# One spelling of a run's flags for every command that starts one (dm-134); kept here by
# name for the callers that read them from this module.
from refactory_dsh.run_flags import DELIVERY_FLAGS, slug  # noqa: F401

#: The authoring modes, by the verb a person names them with.
AUTHORING: dict[str, str] = {
    "create": "default_pack/create",
    "design": "default_pack/design",
    "edit": "default_pack/edit",
}

#: Verbs the console already answers, so `refactory <verb>` is `console <verb>`.
READ_VERBS: tuple[str, ...] = (
    "help", "docs", "workers", "profiles", "profile-save", "profile-resolve", "comparison",
    "runtime", "status", "graph-control", "runs", "artifacts", "leaderboard", "candidate", "best", "adopt", "steer", "stop",
)

#: One-line descriptions for each console verb, shown in `refactory --help`.
_VERB_HELP: dict[str, str] = {
    "help": "live capability schemas, interfaces and operating guide",
    "docs": "read and search the documentation shipped with this build",
    "workers": "effective project worker defaults and provenance",
    "profiles": "list saved immutable profile versions",
    "profile-save": "save a new version of a search profile",
    "profile-resolve": "preview effective settings and immutable search contract",
    "comparison": "all measured, failed and unmeasured candidates with evidence",
    "runtime": "resolved model route and runtime a run would use",
    "status": "where a run is, and the events since an offset",
    "graph-control": "control a graph run: pause, resume, stop, acknowledge",
    "runs": "every run under the root, newest first",
    "artifacts": "what a run left on disk",
    "leaderboard": "candidates by score, with diffs against parent",
    "candidate": "one candidate and its diff",
    "best": "the winner, its state and held-out audit",
    "adopt": "write the winner as a new package",
    "steer": "steer a run: add notes, record verdicts, pause or resume",
    "stop": "request interruption of a run's owned process",
}

#: Package verbs the registry already answers.
PACKAGE_VERBS: tuple[str, ...] = (
    "list", "show", "verify", "smoke", "tools", "add", "import", "remove", "enable", "disable",
)



def _forward(module: str, argv: list[str]) -> int:
    """Run one of the modules that owns a verb, in this process."""
    import importlib

    owner = importlib.import_module(module)
    return int(owner.main(argv))


def _launcher() -> Path:
    """The GUI launcher this checkout ships."""
    return REPO_ROOT / "refactory-dsh"


def _run_argv(identifier: str, args: argparse.Namespace) -> list[str]:
    """One run's arguments, as `refactory_dsh.interactive` spells them.

    `run` is the only way to use a mode, so the run options live on this parser and
    are forwarded only when the target actually names a mode. An option nobody gave
    is left out, so the interactive defaults are the ones that apply.
    """
    from refactory_dsh import run_flags

    forwarded = [identifier]
    if args.intent:
        forwarded += ["--intent", str(args.intent)]
    if args.workdir:
        forwarded += ["--workdir", str(args.workdir)]
    if args.source:
        forwarded += ["--source", str(args.source)]
    if args.source_format:
        forwarded += ["--source-format", str(args.source_format)]
    for pair in args.knob:
        forwarded += ["--knob", pair]
    for pair in args.verdict:
        forwarded += ["--approve", pair]
    if args.timeout:
        forwarded += ["--timeout", str(args.timeout)]
    if args.provider:
        forwarded += ["--provider", str(args.provider)]
    if args.model:
        forwarded += ["--model", str(args.model)]
    return forwarded + run_flags.interactive_options(args)


def _worktree_knobs(args: argparse.Namespace, *, deliver: bool = True) -> list[str]:
    """`--target`, `--base`, `--no-worktree`, `--setup`, `--generate` and, with ``deliver``, delivery's, as knobs."""
    from refactory_dsh.run_flags import worktree_knobs

    return worktree_knobs(args, deliver=deliver)


def _bound_task_refusal(identifier: str, task_ref: str) -> str | None:
    """Why `refactory run <package>/<mode> --task REF` is refused when the mode binds its
    own Task, or binds none: ``--task`` is create's flag, and such a mode would otherwise
    refuse it as an unknown knob. ``None`` when the mode takes a ``task_ref`` knob itself
    or cannot be read here (the run then goes on and says why itself)."""
    from refactory_dsh import registry
    from refactory_dsh.paths import person_project

    try:
        mode = registry.resolve(person_project(), identifier)[1]()
        if "task_ref" in mode.knob_names():
            return None
        bound = [node.task_ref for node in mode.graph().nodes.values()
                 if node.kind == "data" and node.task_ref]
    except Exception:  # noqa: BLE001 -- the run itself reports a mode it cannot load
        return None
    if bound:
        return (f"refactory: --task is for create; {identifier} already uses its Task "
                f"{', '.join(dict.fromkeys(bound))}. Run it without --task.")
    return (f"refactory: --task is for create; {identifier} binds no Task. "
            "Run it without --task.")


def _names_a_mode(text: str) -> bool:
    """Whether `text` is a well-formed `<package>/<mode>` identifier.

    The shape decides, not the registry. A brief that mentions a path has a slash too,
    and a mistyped mode name should be refused by the runner as an unknown package,
    not taken as a one-word brief.
    """
    from refactory_dsh.nn.package import PackageError, split

    try:
        split(text)
    except PackageError:
        return False
    return True


def cmd_ceo(args: argparse.Namespace) -> int:
    """Describe what you want: an authoring mode, or a mode to run.

    A positional that is a mode identifier (`pkg/mode`) *runs* that mode; anything
    else, a brief that mentions a path included, is what you are asking for, and
    `--mode` says what to do about it. That is the whole contract, and it is why the
    default is `design`: the headline case is "I have an idea", not "I have a mode".
    """
    from refactory_dsh import run_flags

    target = str(args.what)
    mode = str(args.mode or "")
    runs_a_mode = "/" in mode if mode else _names_a_mode(target)
    identifier, authoring = "", ""
    if not runs_a_mode:
        if mode.endswith("_fast"):
            print("refactory: fast modes were removed; use create, edit or design",
                  file=sys.stderr)
            return 2
        if mode == "" or mode == "design":
            identifier, authoring = AUTHORING["design"], "design"
        elif mode in AUTHORING:
            identifier, authoring = AUTHORING[mode], mode
        else:
            print(
                f"refactory: --mode {mode!r} is not one of "
                f"{', '.join(sorted(AUTHORING))} or <package>/<mode>",
                file=sys.stderr,
            )
            return 2
    # A flag a run would ignore is refused, not dropped: the person meant it. The walker's
    # mains refuse the same flags with the same messages (`run_flags`, dm-134).
    # A design variant (`refactory design --mode <package>/<mode>`) runs in design's
    # place with design's flags: only the mode the run starts differs.
    variant = str(getattr(args, "variant", "") or "")
    if variant and not run_flags.is_design(variant):
        print(f"refactory: --mode {variant!r} is not a design variant: `refactory design "
              "--mode` takes a shipped mode built on design, as <package>/<mode>",
              file=sys.stderr)
        return 2
    problem = (run_flags.variant_refusal(variant, args) if variant else None) or \
        run_flags.refusal(args, identifier or None, runtime=run_flags.SPINE,
                          label=f"--mode {mode or 'design'}")
    if problem:
        print(problem, file=sys.stderr)
        return 2
    if args.target:
        from pathlib import Path as _P
        _target_path = _P(args.target).expanduser().resolve()
        if _target_path.is_dir() and (_target_path / ".git").exists():
            try:
                from refactory_dsh.worktree import repository_root
                repository_root(_target_path)
            except ValueError as exc:
                hint = ""
                if "has no commits" in str(exc):
                    hint = " On a new machine, set git user.name and user.email first."
                print(f"refactory: {exc}{hint}", file=sys.stderr)
                return 2

    if runs_a_mode:
        if args.task_ref:
            problem = _bound_task_refusal(mode or target, args.task_ref)
            if problem:
                print(problem, file=sys.stderr)
                return 2
        # A named mode takes them as its knobs; one that does not declare them refuses them by name.
        args.knob = run_flags.knobs(args, None, name=args.name, revision=args.revise,
                                    named=mode or target)
        return _forward("refactory_dsh.interactive", _run_argv(mode or target, args))

    from refactory_dsh.brief_guard import require_brief
    try:
        require_brief(target, source="what")
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    # An invalid package name stops the run before any model call.
    if args.name and authoring in ("create", "edit"):
        from refactory_dsh.nn.package import check_name

        problem = check_name(args.name)
        if problem:
            print(f"refactory: {problem}", file=sys.stderr)
            return 2
    check = str(args.check or "")
    if authoring == "design" and not check:
        print(
            "refactory: design needs --check \"<command that proves it works>\", because a "
            "design nobody can run is not a finished one",
            file=sys.stderr,
        )
        return 2

    if authoring == "edit" and not args.revise:
        print(
            "refactory: --mode edit needs --revise <package>/<mode> — the mode to revise; "
            "without it an \"edit\" is a creation that cannot report what changed",
            file=sys.stderr,
        )
        return 2

    if args.revise:
        from refactory_dsh.nn.chain import chain_stages, chain_stages_from_class, refuse_chain
        from refactory_dsh.nn.package import PackageError
        from refactory_dsh.paths import person_project, untrusted_project
        from refactory_dsh import registry as _registry
        _stages = None
        try:
            _, _revise_cls = _registry.resolve(person_project(), args.revise)
        except PackageError:
            _hint = "`refactory list` shows what is available here"
            _untrusted = untrusted_project()
            if _untrusted is not None:
                _hint += (f"; {_untrusted} has packages but is not trusted — "
                          f"run `refactory trust {_untrusted}` or set "
                          f"REFACTORY_PROJECT={_untrusted}")
            print(f"refactory: cannot find {args.revise} here; {_hint}", file=sys.stderr)
            return 2
        if _revise_cls is not None:
            try:
                _stages = chain_stages(_revise_cls().graph())
            except Exception:
                _stages = chain_stages_from_class(_revise_cls)
        if _stages:
            print(f"refactory: {refuse_chain(args.revise, _stages)}", file=sys.stderr)
            return 2

    if authoring == "create" and not args.revise:
        # The mode refuses this at its own first node, which is a profile boot later; a
        # directive nobody gave is worth saying in milliseconds instead.
        from refactory_dsh.create_ops import CREATION_DIRECTIVE

        given = {pair.split("=", 1)[0] for pair in args.knob if "=" in pair}
        if not args.task_ref and not args.single_shot and not ({"task_ref", "single_shot"} & given):
            print(f"refactory: {CREATION_DIRECTIVE}", file=sys.stderr)
            return 2
    knobs = run_flags.knobs(args, identifier, brief=target, name=args.name or slug(target), revision=args.revise)
    forwarded = [variant or identifier, "--intent", target]
    if args.timeout:
        forwarded += ["--timeout", str(args.timeout)]
    for pair in knobs:
        forwarded += ["--knob", pair]
    if args.provider:
        forwarded += ["--provider", str(args.provider)]
    if args.model:
        forwarded += ["--model", str(args.model)]
    if args.workdir:
        forwarded += ["--workdir", str(args.workdir)]
    # The person answers `gate_strategy` at the terminal. `--approve` is for a run
    # with nobody sitting there, and it is an explicit act rather than a default.
    for pair in args.verdict:
        forwarded += ["--approve", pair]
    forwarded += run_flags.interactive_options(args)
    first = target.split('\n', 1)[0]
    short = first[:80] + '…' if len(first) > 80 else first
    print(f"refactory: {authoring}{f' ({variant})' if variant else ''} — {short}", file=sys.stderr)
    return _forward("refactory_dsh.interactive", forwarded)


def cmd_list(args: argparse.Namespace) -> int:
    """What this checkout can do.

    Readable by default -- a person typed this -- and JSON behind `--json`, which is
    what a script or the CEO gets from the same console.
    """
    from refactory_dsh import registry

    if args.json:
        if args.what == "packages":
            return _forward("refactory_dsh.registry", ["list", "--json"])
        return _forward("refactory_dsh.console", ["modes"])
    from refactory_dsh.paths import person_project

    # The trusted project the working directory is in, as `run` resolves a mode against it;
    # an untrusted one's packages are never imported (`main` says how to trust it).
    print(registry.render_catalogue(person_project()), end="")
    return 0


def _say_if_untrusted() -> None:
    """One line, when the working directory is in a project the person has not trusted:
    its packages are not used, and how to trust it."""
    from refactory_dsh.paths import untrusted_project
    from refactory_dsh.trust import advice

    found = untrusted_project()
    if found is not None:
        print(advice(found), file=sys.stderr)


def cmd_trust(args: argparse.Namespace) -> int:
    """Trust a project, so `run` and `list` run its packages (`trust`)."""
    from refactory_dsh.paths import find_project
    from refactory_dsh.trust import trust

    folder = Path(args.folder).expanduser() if args.folder else (find_project() or Path.cwd())
    if not folder.is_dir():
        print(f"refactory: {folder} is not a folder", file=sys.stderr)
        return 2
    trusted = trust(folder)
    print(f"refactory: trusted {trusted}: `refactory run` and `refactory list` run from it, or any "
          "folder inside it, now use the packages in its .factory/packages")
    return 0



def cmd_ui(args: argparse.Namespace) -> int:
    """The GUI, launched from this checkout (the panel and the tool both live here)."""
    launcher = _launcher()
    if not launcher.exists():
        print(f"refactory: no launcher at {launcher}", file=sys.stderr)
        return 2
    # Only a port the person named is checked: without --port the launcher takes the
    # profile's own port, which this command does not know.
    problem = _port_in_use(args.port) if args.port else ""
    if problem:
        print(problem, file=sys.stderr)
        return 1
    forwarded = [str(launcher)]
    if args.port:
        forwarded += ["--port", str(args.port)]
    if args.no_open:
        forwarded.append("--no-open")
    return subprocess.call(forwarded, cwd=str(REPO_ROOT))


def _port_in_use(port: int) -> str:
    """If ``port`` is bound by a live listener, return an error message.

    Uses SO_REUSEADDR so a socket in TIME_WAIT (the normal state right after the
    UI stops) does not trigger a false positive.  Checks both IPv4 and IPv6.
    """
    import socket

    import errno

    for family, addr in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            sock = socket.socket(family, socket.SOCK_STREAM)
        except OSError:
            continue  # this family is not available here (e.g. no IPv6): nothing to check
        with sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((addr, port))
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    continue  # e.g. ::1 not assigned: not evidence the port is taken
                suggestion = _next_free_port(port + 1)
                hint = f" e.g. --port {suggestion}" if suggestion else ""
                return f"refactory: port {port} is in use; pick another with --port,{hint}"
    return ""


def _next_free_port(start: int, limit: int = 10) -> int | None:
    """The first free port at or above ``start``, checking up to ``limit`` ports."""
    import socket

    for candidate in range(start, start + limit):
        if candidate > 65535:
            break
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind(("127.0.0.1", candidate))
                return candidate
            except OSError:
                continue
    return None


def cmd_doctor(args: argparse.Namespace) -> int:
    """Whether this machine can run a mode, and what to do about anything missing."""
    from importlib import metadata as _meta
    print(f"refactory {_meta.version('refactory-dsh')}")
    checks: list[tuple[str, bool | None, str]] = []
    interpreter = Path(sys.executable)
    version = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    # What pyproject.toml declares (`requires-python`), so doctor and the installer agree.
    checks.append(("python >= 3.11", sys.version_info >= (3, 11), version))
    checks.append(("uv", shutil.which("uv") is not None, shutil.which("uv") or "install from https://docs.astral.sh/uv"))
    checks.append(("node >= 22.19", _node_ok(), node_bin()))
    for module, why in (("refactory_dsh", "this package"),):
        try:
            __import__(module)
            checks.append((f"import {module}", True, why))
        except Exception as exc:  # the whole point is to report it, not to raise
            checks.append((f"import {module}", False, f"{exc}"))
    try:
        from refactory_dsh import dsh_profile

        # One row per target. `graph` is what a mode runs on; `refactory` is
        # what the GUI boots over the harness's own `web` template, whose rows are
        # never written into the harness profile. A target may carry more than one
        # layer, so the row aggregates every gap it still has. The attached Martty
        # target is shown only once the operator has that profile: a profile that
        # does not exist has not chosen a re:factory path and must not read as a
        # broken install.
        session_home = dsh_profile.dsh_home()
        worker_home = dsh_profile.model_home()
        checks.append(("DSH installation/session home", True, str(session_home)))
        checks.append(("DSH model home", True, str(worker_home)))
        if worker_home != session_home:
            problem = dsh_profile.requirement(home=worker_home)
            checks.append(("DSH model profile 'graph'", problem is None,
                           problem or str(dsh_profile.profile_dir(home=worker_home))))
        gaps = dsh_profile.readiness_gaps()
        for entry in dsh_profile.TARGETS:
            if not entry.owned and not (
                dsh_profile.profile_dir(entry.profile) / "package.json"
            ).exists():
                continue
            problems = [reason for name, _bundle, reason in gaps if name == entry.profile]
            # Show which checkout the graph bundle comes from on the ok row too.
            ok_detail = f"{dsh_profile.profile_dir(entry.profile)} — {entry.why}"
            if entry.owned and not problems:
                for key in entry.layers:
                    layer = dsh_profile.LAYERS[key]
                    resolved = dsh_profile.bundle_checkout_root(entry.profile, layer.bundle)
                    if resolved is not None:
                        ok_detail += f" (bundle: {resolved})"
                        break
            checks.append((
                f"DSH profile {entry.profile!r}",
                not problems,
                " | ".join(problems) or ok_detail,
            ))
        # A harness-owned profile an older install mutated. The migration is
        # stated, not performed: it is the operator's machine state, so the row
        # fails with the exact command and the operator decides when to run it.
        for profile, bundles in dsh_profile.stale_mutations():
            checks.append((
                f"DSH profile {profile!r} (harness-owned)",
                False,
                "carries re:factory layers from the old install; migrate with "
                f"`{dsh_profile.migration_command(profile, bundles)}`",
            ))
    except Exception as exc:
        checks.append(("DSH profiles", False, str(exc)))
    try:
        from refactory_dsh import harness_check

        outcome = harness_check.check()
        if outcome.serving is None:
            checks.append((
                "harness pin vs serving dsh", True,
                f"pinned {outcome.pinned.version or 'unknown version'}; no separate dsh on "
                f"PATH, so the pinned launcher is the serving harness",
            ))
        else:
            checks.append((
                "harness pin vs serving dsh", outcome.ok,
                outcome.reason or (
                    f"pinned and serving both report {outcome.pinned.version} "
                    f"({outcome.serving.launcher})"
                ),
            ))
    except Exception as exc:
        checks.append(("harness pin vs serving dsh", False, str(exc)))
    if getattr(args, "run", None):
        try:
            run_path = Path(args.run).expanduser().resolve()
            rc_path = run_path / ".refactory" / "run-config.json"
            if not rc_path.exists():
                checks.append(("run driver", False, f"no run-config.json at {rc_path}"))
            else:
                rc_data = json.loads(rc_path.read_text())
                drv = rc_data.get("driver", {})
                checks.append(("run driver commit", True, drv.get("commit", "unknown")[:12]))
                checks.append(("run driver profile", True, drv.get("profile", "graph")))
                pin_co = drv.get("pin_checkout")
                checks.append(("run pinned", True if pin_co else None,
                                str(pin_co or "no pin — driver has not moved")))
                if pin_co and not Path(pin_co).is_dir():
                    checks.append(("pin checkout exists", False, f"{pin_co} is missing"))
                elif pin_co:
                    checks.append(("pin checkout exists", True, str(pin_co)))
        except Exception as exc:
            checks.append(("run driver", False, str(exc)))
    try:
        from refactory_dsh import registry

        count = len(registry.installed_names(REPO_ROOT))
        checks.append(("packages of modes", count > 0, f"{count} package(s) under {REPO_ROOT}"))
    except Exception as exc:
        checks.append(("packages of modes", False, str(exc)))

    # The Claude Code a claude_code worker runs: the one the route (a flag, the project
    # file) or REFACTORY_CLAUDE_EXECUTABLE chooses, else the one the Agent SDK bundles.
    try:
        from refactory_dsh import worker_config, workers
        from refactory_dsh.paths import dsh_root, project_root

        effective = worker_config.effective(project_root())
        chosen = effective["settings"].get("claude_executable", "")
        origin = effective["provenance"]["fields"].get("claude_executable", "")
        if not chosen and os.environ.get(workers.CLAUDE_EXECUTABLE_ENV):
            chosen, origin = workers.claude_executable_choice({}), workers.CLAUDE_EXECUTABLE_ENV
        if chosen:
            runs = os.path.isfile(chosen) and os.access(chosen, os.X_OK)
            found = workers.claude_code_version(chosen) if runs else ""
            checks.append(("claude_code executable", bool(found), f"{chosen} (from {origin}): " + (
                f"Claude Code {found}" if found else
                "reports no version" if runs else "missing or not executable")))
        elif (bundled := workers.bundled_claude_code(dsh_root())) is None:
            checks.append(("claude_code executable", None,
                           f"{workers.PACKAGES['claude_code']} is not installed (only claude_code workers need it)"))
        else:
            checks.append(("claude_code executable", True if bundled["path"] else None,
                           (f"{bundled['path'] or 'no platform binary found'} (bundled with "
                            f"{workers.CLAUDE_AGENT_SDK} {bundled['sdk_version']}): Claude Code "
                            f"{bundled['version'] or 'unknown'}")))
    except Exception as exc:
        checks.append(("claude_code executable", False, str(exc)))

    # A claude_code worker always compacts its conversation as it fills (flag settings), so a
    # long step does not end "Prompt is too long"; the person's own Claude Code setting and
    # shell switches are named because they are what the worker overrides, never changes.
    try:
        from refactory_dsh import workers
        from refactory_dsh.paths import dsh_root

        compaction = workers.claude_code_compaction(dsh_root())
        if compaction is None:
            checks.append(("claude_code compaction", None,
                           f"{workers.PACKAGES['claude_code']} is not installed (only claude_code workers need it)"))
        elif not compaction["forced"]:
            checks.append(("claude_code compaction", False,
                           ("the installed Claude Code adapter does not turn compaction on; its patch is "
                            "not applied — re-run ./install.sh")))
        else:
            notes = []
            if compaction["person"] is False:
                notes.append("your own autoCompactEnabled=false in ~/.claude.json applies only to you")
            if compaction["dropped"]:
                notes.append(f"{', '.join(compaction['dropped'])} in this environment is not passed to workers")
            checks.append(("claude_code compaction", True, "on for every claude_code worker"
                           + (f" ({'; '.join(notes)})" if notes else "")))
    except Exception as exc:
        checks.append(("claude_code compaction", False, str(exc)))

    # The run model (dm-258): the route a run here would get — a flag, the environment,
    # the project file or the one stored choice, resolved exactly as a run resolves it
    # (`refactory runtime` shows the same). Its provider's key is the one checked, never
    # the headless profile's default.
    route: dict[str, str] = {}
    declared: dict = {}
    try:
        from refactory_dsh import dsh_profile, worker_config
        from refactory_dsh.console import model_route
        from refactory_dsh.model import half_route_refusal, undefined_provider_refusal
        from refactory_dsh.paths import person_project

        # The project a run started here uses (`person_project`), so its workers file is
        # the one checked: this checkout, a trusted project you stand in, or REFACTORY_PROJECT.
        here = person_project()
        resolved = model_route(here, provider=str(getattr(args, "provider", "") or ""),
                               model=str(getattr(args, "model", "") or ""))
        declared = worker_config.effective(here)["settings"].get("provider_config") or {}
        route = {"provider": resolved["provider"], "model": resolved["model"]}
        undefined = undefined_provider_refusal(route["provider"], project=here, declared=declared)
        if resolved["worker_backend"] != "dsh":
            checks.append(("run model", None, f"{resolved['worker_backend']} workers use their own model settings"))
            route = {}
        elif undefined:
            checks.append(("run model", False, undefined))
            route = {}
        elif route["provider"] and route["model"]:
            checks.append(("run model", True, f"{route['provider']}/{route['model']} ({resolved['source']['provider']})"))
        elif half_route_refusal(route["provider"], route["model"]):
            checks.append(("run model", False, half_route_refusal(route["provider"], route["model"])))
            route = {}
        else:
            keyed, refusal = dsh_profile.first_run_plan()
            if refusal or not keyed:
                checks.append(("run model", False, refusal))
                route = {}
            else:
                route = keyed[0]
                checks.append(("run model", None,
                               f"none chosen yet; the first run will use {route['provider']}/{route['model']}, "
                               "the only provider with a key (`refactory model set` chooses another)"))
    except Exception as exc:
        checks.append(("run model", False, str(exc)))
        route = {}

    if route.get("provider") in declared:
        # A provider the workers file declares: the sandbox probe cannot see it (its route
        # is added per run), so its two parts are checked here: the protocol and the key.
        checks.append(("sandbox model configuration", *_declared_provider_check(
            route["provider"], route["model"], declared[route["provider"]])))
    elif route.get("provider") and route.get("model"):
        try:
            from tempfile import TemporaryDirectory
            from refactory_dsh.model import DshModelClient
            from refactory_dsh.sandbox import model_readiness

            client = DshModelClient(provider=route["provider"], model=route["model"])
            with TemporaryDirectory(prefix="refactory-readiness-") as work:
                readiness = model_readiness(Path(work), model_context=client.context())
            unverified = readiness.get("status") == "diagnostic-unavailable"
            detail = f"{readiness['provider']}/{readiness['model']}: "
            if unverified:
                detail += ("the key could not be checked here; authentication not tested"
                           " — the first run tests it (try a cheap mode with `refactory run <pkg>/<mode>`)")
            else:
                detail += f"{readiness['status']}; authentication not tested"
            checks.append(("sandbox model configuration", None if unverified else True, detail))
        except Exception as exc:
            checks.append(("sandbox model configuration", False, str(exc)))

    width = max(len(name) for name, _ok, _detail in checks)
    for name, ok, detail in checks:
        marker = "ok  " if ok is True else "MISS" if ok is False else "WARN"
        print(f"  {marker}  {name:<{width}}  {detail}")
    bad = [name for name, ok, _detail in checks if ok is False]
    if bad:
        print(f"\nrefactory doctor: {len(bad)} problem(s): {', '.join(bad)}")
        return 1
    if any(ok is None for _name, ok, _detail in checks):
        print("\nrefactory doctor: local prerequisites ready; model configuration unverified (authentication not tested)")
    else:
        print("\nrefactory doctor: local configuration ready (authentication not tested) — try `refactory list`, or `refactory run \"an idea\" --mode design`")
    return 0


def _declared_provider_check(provider: str, model: str, profile: dict) -> tuple[bool | None, str]:
    """``doctor``'s verdict on a provider ``refactory.workers.json`` declares: its ``api`` is
    a protocol refactory speaks, and the key its ``apiKeyEnv`` names is set where DSH looks
    (the credential store, the environment, a ``.env``). A missing key or a wrong ``api`` is
    a problem; with both right it is a warning only because authentication is not tested."""
    from refactory_dsh import dsh_profile
    from refactory_dsh.worker_config import PROVIDER_APIS

    api = profile.get("api")
    if api is not None and api not in PROVIDER_APIS:
        return False, (f"{provider}: api is {api!r} in refactory.workers.json; use one of "
                       f"{', '.join(PROVIDER_APIS)}")
    reference = profile.get("apiKeyEnv")
    if not reference:
        return None, (f"{provider}/{model}: no apiKeyEnv declared, so no key is checked; "
                      "authentication not tested — the first run tests it")
    found = dsh_profile.credential_set(str(reference))
    if found is None:
        return None, (f"{provider}/{model}: the key {reference} could not be checked here; "
                      "authentication not tested — the first run tests it")
    if not found["configured"]:
        return False, (f"{provider} needs the key {reference}, and it is not set. Export it "
                       f"(`export {reference}=<your key>`) or add {reference}=<your key> to "
                       f"{dsh_profile.model_home() / '.env'}, then run `refactory doctor` again")
    where = {"env": "your environment", "file": "the credential store"}.get(
        str(found.get("source")), "a .env file")
    return None, (f"{provider}/{model}: key {reference} is set (in {where}), api "
                  f"{api or 'the provider default'}; authentication not tested — the first run tests it")


def _runtime_summary(payload: dict) -> str:
    """One-line summary of the runtime context for human readers."""
    nested = payload.get("nested") or {}
    provider = nested.get("provider", "")
    model = nested.get("model", "")
    source_dict = (payload.get("model_route") or {}).get("source") or {}
    source = source_dict.get("model") or source_dict.get("provider") or "none"
    ready = nested.get("ready")
    ready_word = "yes" if ready is True else "no" if ready is False else "unverified"
    return f"model: {provider}/{model} ({source}) · ready: {ready_word}"


def _runtime_human(argv: list[str]) -> int:
    """Print a one-line summary before the JSON for ``refactory runtime``."""
    import contextlib
    import io as _io

    buf = _io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = _forward('refactory_dsh.console', argv)
    raw = buf.getvalue()
    try:
        if code != 0:
            return code
        payload = json.loads(raw)
        if isinstance(payload, dict):
            print(_runtime_summary(payload), file=sys.stderr)
    except (json.JSONDecodeError, TypeError):
        pass
    finally:
        print(raw, end='')
    return code


def _smoke_without_a_model(identifier: str) -> str:
    """Why `package smoke` cannot check this mode, or the empty string.

    `smoke` runs a mode with no model client, which is the right default: a check
    that quietly made paid calls would be a nasty surprise. A mode whose graph has
    an `agent` node therefore cannot be smoked at all, and the honest answer is to
    say so and name the command that does supply a model, rather than to fail deep
    inside the executor with "agent node 'draft' needs a model client".
    """
    try:
        from refactory_dsh import registry
        from refactory_dsh.paths import person_project

        mode = registry.resolve(person_project(), identifier)[1]()
        graph = mode.build()
    except Exception:
        return ""
    agents = [node.id for node in graph.nodes.values() if node.kind == "agent"]
    if not agents:
        return ""
    return (
        f"refactory: {identifier} calls a model ({len(agents)} agent node(s): "
        f"{', '.join(agents)}), and `package smoke` supplies none by default.\n"
        f"           add --model to score it, or use `refactory run {identifier}` to run it on DSH."
    )


def _node_ok() -> bool:
    """Whether the Node this repository needs is runnable."""
    try:
        out = subprocess.run([str(node_bin()), "--version"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return False
    match = re.search(r"v(\d+)\.(\d+)", out.stdout)
    if not match:
        return False
    major, minor = int(match.group(1)), int(match.group(2))
    return major > 22 or (major == 22 and minor >= 19)


def _show_console_verb_help(verb: str) -> None:
    """Print the console's own help for a verb, as ``refactory <verb>``."""
    from refactory_dsh.console import _parser as _console_parser

    parser = _console_parser()
    for action in parser._subparsers._actions:
        if isinstance(action, argparse._SubParsersAction):
            subparser = action.choices.get(verb)
            if subparser is not None:
                subparser.prog = f"refactory {verb}"
                subparser.print_help()
                return
    print(f"usage: refactory {verb} [options]\n\n{_VERB_HELP.get(verb, verb)}")


#: What `refactory run`'s exit status says: the one text docs/cli.md ("Exit codes") and
#: the README repeat word for word (`test_draft_ending` holds them to it).
RUN_EXIT_STATUS = (
    "Exit status: 0 the run finished (create: the package is installed; design: "
    "its pull request or branch is ready); 4 it delivered its best attempt as a draft (a "
    "create or edit package kept aside, not installed, or a design's draft pull request); "
    "5 done, unverified (--unverified-ok makes it 0); any other code means it did not "
    "finish (a bad argument, a stop, a failure, or the worker's own exit code passed on). "
    "The run's last line says which."
)


#: `--task` on `run` and on `create|edit|design`: one text, so the two helps cannot drift.
_TASK_HELP = ("create only: the class of work, as a Task the produced harness binds a data "
              "node to (module:Class, a registered name, or a task card .toml); the harness "
              "then runs its subgraph once per item the Task lists. The Task is bound when "
              "the mode is created; to use another Task, edit the mode or create it again")


def build_parser() -> argparse.ArgumentParser:
    """The command line, with one verb per question a person has."""
    parser = argparse.ArgumentParser(
        prog="refactory",
        description="Create a mode, use it, optimize it, use it again.",
        epilog=(
            "Start with `refactory doctor`, then `refactory list`, then "
            "`refactory run \"an idea\" --mode design`."
        ),
    )
    sub = parser.add_subparsers(dest="verb", required=True)

    run_parser = sub.add_parser(
        "run",
        help="describe what you want: it designs or builds it (or run the mode you name)",
        description=(
            "Give it an idea and a mode, or name a mode to run. An authoring mode runs on "
            "DSH with your terminal attached, so the plan-approval gate reaches you."
        ),
        epilog=RUN_EXIT_STATUS,
    )
    run_parser.add_argument("what", help="what you want, or <package>/<mode> to run")
    run_parser.add_argument(
        "--mode", default="",
        help="design (the default), create, edit, or <package>/<mode>",
    )
    run_parser.add_argument("--revise", default="", metavar="PKG/MODE", help="edit only: the mode to revise")
    run_parser.add_argument(
        "--task", default="", metavar="TASK_REF", dest="task_ref",
        help=_TASK_HELP,
    )
    run_parser.add_argument(
        "--single", action="store_true", default=False, dest="single_shot",
        help="create only: build a harness for one run of one thing, with no Task "
             "binding; one of --task or --single is required",
    )
    # Every other flag is a run's, spelled as the walker's mains spell it (dm-134).
    from refactory_dsh import run_flags
    run_flags.add_arguments(run_parser)

    # ── top-level authoring verbs: `refactory design|create|edit` ──
    # Each is `refactory run --mode <verb>` with the same flags.
    for _verb, _desc in (
        ("design", "describe what you want: it designs a checked artifact (default mode)"),
        ("create", "describe what you want: it builds a new package of modes"),
        ("edit", "describe what you want: it revises an existing mode"),
    ):
        _p = sub.add_parser(_verb, help=_desc, description=run_parser.description)
        _p.add_argument("what", help="what you want, or <package>/<mode> to run")
        _p.add_argument("--revise", default="", metavar="PKG/MODE", help="edit only: the mode to revise")
        _p.add_argument(
            "--task", default="", metavar="TASK_REF", dest="task_ref",
            help=_TASK_HELP,
        )
        _p.add_argument(
            "--single", action="store_true", default=False, dest="single_shot",
            help="create only: build a harness for one run of one thing, with no Task "
                 "binding; one of --task or --single is required",
        )
        if _verb == "design":
            _p.add_argument(
                "--mode", default="", metavar="PKG/MODE", dest="variant",
                help="a design variant to run instead of design, with design's flags "
                     "(e.g. team_design/design)",
            )
        run_flags.add_arguments(_p)

    optimize = sub.add_parser("optimize", help="search a mode's architecture and knobs")
    optimize.add_argument("mode", help="the mode, as <package>/<name>")
    # A short list; every other setting is a profile's (`refactory profile-save`).
    from refactory_dsh.profiles import add_cli_arguments
    add_cli_arguments(optimize)

    trusting = sub.add_parser(
        "trust", help="let `run` and `list` run the packages of a project you trust",
        description=("A project's packages are code, so a project found by walking up from "
                     "the working directory runs only once you trust it. Trust is kept in "
                     "refactory's own folder, never in the project."))
    trusting.add_argument("folder", nargs="?", default="",
                          help="the project (default: the one the working directory is in, else it)")
    listing = sub.add_parser("list", help="what this checkout can do")
    listing.add_argument("what", nargs="?", default="modes", choices=["modes", "packages"])
    listing.add_argument("--json", action="store_true", help="the console's JSON instead of the listing")

    for verb in READ_VERBS:
        sub.add_parser(verb, help=_VERB_HELP.get(verb, verb))

    projects = sub.add_parser("projects", help="list the projects design runs work on; `projects prune` cleans up")
    projects.add_argument("what", nargs="?", choices=("list", "prune"), help="its own arguments pass through")

    # `refactory graph-op` takes its own arguments (`graph_op.main`), forwarded before argparse.
    sub.add_parser("graph-op", help="add structure to a mode with one of the outer loop's "
                                    "operators, as a change to its code; `graph-op --help` lists them")
    package = sub.add_parser("package", help="manage packages of modes")
    package.add_argument(
        "what", nargs="?", choices=PACKAGE_VERBS,
        help="the registry verb; its own arguments pass through",
    )

    # ── mode utilities ──
    mode_group = sub.add_parser(
        "mode", help="mode utilities: inspect a mode's contract card",
    )
    mode_sub = mode_group.add_subparsers(dest="mode_action", required=True)
    mode_card = mode_sub.add_parser(
        "card", help="print the contract card for a mode",
    )
    mode_card.add_argument("mode_ref", help="<package>/<name>, or a path to a package directory")
    mode_card.add_argument("--json", action="store_true", help="JSON output")

    # ── the run model ──
    model_group = sub.add_parser(
        "model", help="the model every run uses: one choice, shared with Settings → Models",
        description="Every run uses one model choice, stored where Settings → Models writes it. "
                    "--provider/--model on a command override it for that run only.",
    )
    model_sub = model_group.add_subparsers(dest="model_action", required=True)
    model_set = model_sub.add_parser("set", help="store the model every run uses")
    model_set.add_argument("--provider", required=True, help="the provider route, e.g. deepseek-official")
    model_set.add_argument("--model", required=True, help="the model id, e.g. deepseek-v4-pro")
    model_sub.add_parser("show", help="print the stored model choice as JSON")

    # ── code knowledge graph queries ──
    graph_group = sub.add_parser(
        "graph", help="query the code knowledge graph built for a design run",
    )
    graph_help = "path to the code-graph directory or a run directory"
    # Accepted before or after the subcommand; the subcommand's copy has no default, so it
    # never clobbers one given before it.
    graph_group.add_argument("--graph", default="", help=graph_help)
    graph_sub = graph_group.add_subparsers(dest="graph_command", required=True)
    graph_explain = graph_sub.add_parser("explain", help="show a node's callers, callees, importers and contained items")
    graph_explain.add_argument("name", help="the function or symbol name to look up")
    graph_explain.add_argument("--graph", default=argparse.SUPPRESS, help=graph_help)
    graph_callers = graph_sub.add_parser("callers", help="show calls edges into a node")
    graph_callers.add_argument("name", help="the function or symbol name to look up")
    graph_callers.add_argument("--graph", default=argparse.SUPPRESS, help=graph_help)
    graph_query = graph_sub.add_parser(
        "query", help="find the code nodes matching some terms, with their neighbours")
    graph_query.add_argument("terms", nargs="+", help="words to match against names and paths")
    graph_query.add_argument("--depth", type=int, default=1, choices=(1, 2, 3),
                             help="how many hops of neighbours to show (default 1)")
    graph_query.add_argument("--graph", default=argparse.SUPPRESS, help=graph_help)
    graph_path = graph_sub.add_parser(
        "path", help="show the shortest chain of code edges between two nodes")
    graph_path.add_argument("start", help="the first function or symbol name")
    graph_path.add_argument("end", help="the second function or symbol name")
    graph_path.add_argument("--graph", default=argparse.SUPPRESS, help=graph_help)

    # ── the coding-agent playbook (refactory_dsh/playbook_*.py) ──
    from refactory_dsh.playbook_items import CONDITIONS as _PLAYBOOK_CONDITIONS
    from refactory_dsh.playbook_items import PHASES as _PLAYBOOK_PHASES

    playbook_group = sub.add_parser(
        "playbook", help="query, check and update the coding-agent playbook (guides and lessons)",
    )
    root_help = "the repository root (default: the git top level of the current folder)"
    # Accepted before or after the subcommand, as graph's --graph is.
    playbook_group.add_argument("--root", default="", help=root_help)
    playbook_sub = playbook_group.add_subparsers(dest="playbook_command", required=True)
    pb_query = playbook_sub.add_parser(
        "query", help="the area guides and the 3-5 lessons that apply to some paths and a phase")
    pb_query.add_argument("paths", nargs="*", help="the paths you will change (repository-relative)")
    pb_query.add_argument("--changed", nargs="?", const="", default=None, metavar="BASE",
                          help="add the paths changed since BASE (default: origin/main, else main)")
    pb_query.add_argument("--phase", choices=_PLAYBOOK_PHASES, default=None,
                          help="the task phase; lessons scoped to other phases are left out")
    pb_query.add_argument("--limit", type=int, choices=(3, 4, 5), default=5,
                          help="the most lessons to print (default 5)")
    pb_query.add_argument("--graph", default="", metavar="DIR",
                          help="a code-graph directory; print how to ask it about structure")
    pb_query.add_argument("--root", default=argparse.SUPPRESS, help=root_help)
    pb_verify = playbook_sub.add_parser(
        "verify", help="fail on broken lessons, anchors, evidence, guide links or rule copies; "
                       "report stale lessons")
    pb_verify.add_argument("--stamp", action="append", default=[], metavar="ID",
                           help="mark a re-read lesson verified at the merge base (repeatable)")
    pb_verify.add_argument("--base", default="", metavar="REF",
                           help="the base branch --stamp uses (default: origin/main, else main)")
    pb_verify.add_argument("--root", default=argparse.SUPPRESS, help=root_help)
    pb_render = playbook_sub.add_parser(
        "render", help="generate .claude/rules copies from the area guides")
    pb_render.add_argument("--check", action="store_true",
                           help="write nothing; exit 1 when a copy differs from a fresh render")
    pb_render.add_argument("--root", default=argparse.SUPPRESS, help=root_help)
    pb_propose = playbook_sub.add_parser(
        "propose", help="print lesson updates, deprecations and additions for a merged PR as a diff")
    pb_propose.add_argument("sha", help="the merged commit (its title ends in (#N))")
    pb_propose.add_argument("--add", action="store_true",
                            help="also draft a new lesson citing the PR (its claim is yours to write)")
    pb_propose.add_argument("--feedback", action="store_true",
                            help="fold the local helpful/harmful tally into the counters")
    pb_propose.add_argument("--root", default=argparse.SUPPRESS, help=root_help)
    pb_feedback = playbook_sub.add_parser(
        "feedback", help="record locally whether a lesson helped or misled")
    pb_feedback.add_argument("id", nargs="?", default="", help="the lesson id")
    vote = pb_feedback.add_mutually_exclusive_group(required=True)
    vote.add_argument("--helpful", action="store_true", help="the lesson helped")
    vote.add_argument("--harmful", action="store_true", help="the lesson misled")
    vote.add_argument("--clear", action="store_true",
                      help="zero the tally (one lesson, or all) after propose's diff was merged")
    pb_feedback.add_argument("--root", default=argparse.SUPPRESS, help=root_help)
    pb_eval = playbook_sub.add_parser(
        "eval", help="replay merged PRs under the four playbook conditions (calls a model)")
    pb_eval.add_argument("--commit", action="append", default=[], metavar="SHA",
                         help="a merged commit to replay (repeatable; default: the last --last PRs)")
    pb_eval.add_argument("--last", type=int, default=20, help="how many recent merged PRs (default 20)")
    pb_eval.add_argument("--seeds", type=int, default=3, help="trials per case and condition (default 3)")
    pb_eval.add_argument("--condition", action="append", choices=_PLAYBOOK_CONDITIONS, default=[],
                         help="a condition to run (repeatable; default: all four)")
    pb_eval.add_argument("--model", default="", help="the model the agent uses (required)")
    pb_eval.add_argument("--provider", default="", help="the provider route")
    pb_eval.add_argument("--out", default="", metavar="FILE", help="also write the JSON report here")
    pb_eval.add_argument("--root", default=argparse.SUPPRESS, help=root_help)

    ui = sub.add_parser("ui", help="the Web GUI (the tool, the panel, the conversation)")
    ui.add_argument("--port", type=int, default=0, help="default: the launcher's own")
    ui.add_argument("--no-open", action="store_true", help="do not open a browser")

    doctor = sub.add_parser("doctor", help="check local prerequisites and sandbox credential configuration (no model request)")
    doctor.add_argument("--provider", default="", help="provider route to check (default: the stored model choice)")
    doctor.add_argument("--model", default="", help="model to check (default: the stored model choice)")
    doctor.add_argument("--run", type=str, default=None, metavar="DIR",
                        help="check a specific run's driver pin state")

    # ── task checks ──
    task_group = sub.add_parser(
        "task", help="task utilities: check a task's scorer, leaks, IDs and labels",
    )
    task_sub = task_group.add_subparsers(dest="task_action", required=True)
    task_check = task_sub.add_parser(
        "check",
        help="run cheap checks that tell whether a task is sound before anyone optimizes on it",
    )
    task_check.add_argument("task_ref", help="Task reference (module:Class, name, or card.toml)")
    task_check.add_argument("--json", action="store_true", help="machine-readable JSON output")
    task_check.add_argument("--items", type=int, default=None, metavar="N",
                            help="limit checks to N items per part")
    task_check.add_argument("--part", default=None, help="select one part")
    task_check.add_argument("--cases", default=None, metavar="DIR",
                            help="cases directory for file-based tasks")
    task_check.add_argument("--project", default=None, help="project root")

    task_from = task_sub.add_parser(
        "from",
        help="generate a TOML task card from a data source (JSONL, CSV or HF dataset)",
    )
    from refactory_dsh.task_from import add_arguments as _add_task_from_args
    _add_task_from_args(task_from)

    # ── pin management ──
    pin_group = sub.add_parser("pin", help="manage driver pins")
    pin_sub = pin_group.add_subparsers(dest="pin_action", required=True)
    pin_sub.add_parser("list", help="list all pins with commit, creation time and driver checkout")
    pin_sub.add_parser("prune", help="remove pins no run refers to")

    # ── replay verifier ──
    replay = sub.add_parser(
        "replay-verifier",
        help="replay the verifier on an existing run directory and a commit",
        description="Replay the verifier on an existing run directory. "
                    "When --commit is given, a temporary worktree of that commit "
                    "is checked out, the verifier runs against it, and the "
                    "worktree is removed.",
    )
    replay.add_argument("--run", default=None, dest="run_flag", metavar="DIR",
                        help="path to the existing run directory")
    replay.add_argument("--run-dir", default=None, dest="run_dir_flag", metavar="DIR",
                        help="(deprecated: use --run) path to the existing run directory")
    replay.add_argument("--commit", default="", help="commit hash to check out as a temporary worktree")
    replay.add_argument("--provider", default="",
                        help="the verifier's provider route (default: as `refactory run` resolves it)")
    replay.add_argument("--model", default="", help="the verifier's model id")
    replay.add_argument("--effort", default="", help="the verifier's reasoning effort")

    # ── final-eval: score a stopped or killed run ──
    final_eval = sub.add_parser(
        "final-eval",
        help="run only the final test evaluation on an existing run directory",
        description="Resume a run's journal and run only the final test evaluation "
                    "(with test_passes). Use on a stopped or killed run that has no "
                    "test scores. Refuses when the run's code commit differs from "
                    "the current checkout, unless --force.",
    )
    final_eval.add_argument("run_dir", nargs="?", default=None,
                            help="(deprecated: use --run) path to the existing run directory")
    final_eval.add_argument("--run", default=None, dest="run_dir_flag", metavar="DIR",
                            help="path to the existing run directory")
    final_eval.add_argument("--test-passes", type=int, default=0, metavar="N",
                            help="override the run's test_passes (0 keeps the run's setting)")
    final_eval.add_argument("--force", action="store_true",
                            help="run even when the code commit differs from the current checkout")

    return parser


def main(argv: list[str] | None = None) -> int:
    """Dispatch one verb onto the module that owns it. A refusal to run or load
    model-written code where nothing can shield it (`run_confine.ConfinementRefused`) is
    said as its own text, on any verb, never as a traceback."""
    from refactory_dsh.run_confine import ConfinementRefused

    try:
        return _main(argv)
    except ConfinementRefused as exc:
        print(f"refactory: {exc}", file=sys.stderr)
        return 1


def _main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    if argv == ["--version"]:
        from importlib import metadata
        print(f"refactory {metadata.version('refactory-dsh')}")
        return 0

    # The run-reading verbs and the package verbs take the console's and the
    # registry's own arguments verbatim -- including flags -- so they are forwarded
    # before argparse, which would otherwise try to claim `--run` for itself.
    # When --help is requested, show the console's own help with the right prog name.
    READABLE_VERBS = {'status', 'steer', 'graph-control'}
    if argv and argv[0] in READ_VERBS:
        verb = argv[0]
        if '--help' in argv or '-h' in argv:
            _show_console_verb_help(verb)
            return 0
        if verb == 'runtime':
            return _runtime_human(argv)
        if verb in ('leaderboard', 'best', 'adopt') and '--json' not in argv:
            # Their answer is JSON; their refusal is a sentence a person reads, once.
            import contextlib
            import io as _io
            buf = _io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = _forward('refactory_dsh.console', argv)
            raw = buf.getvalue()
            try:
                found = json.loads(raw) if code != 0 else None
            except ValueError:
                found = None
            if isinstance(found, dict) and set(found) == {'error'}:
                print(f"refactory: {found['error']}", file=sys.stderr)
            else:
                print(raw, end='')
            return code
        if verb in READABLE_VERBS and '--json' in argv:
            forward_argv = [arg for arg in argv if arg != '--json']
            return _forward('refactory_dsh.console', forward_argv)
        if verb in READABLE_VERBS:
            import contextlib
            import io as _io
            buf = _io.StringIO()
            with contextlib.redirect_stdout(buf):
                code = _forward('refactory_dsh.console', argv)
            raw = buf.getvalue()
            if code != 0:
                try:
                    error_payload = json.loads(raw)
                    error_msg = error_payload.get('error', '') if isinstance(error_payload, dict) else ''
                except (json.JSONDecodeError, AttributeError, TypeError):
                    error_msg = ''
                if error_msg:
                    print(f'refactory: {error_msg}', file=sys.stderr)
                else:
                    print(f'refactory: {raw}', file=sys.stderr, end='')
                return code
            try:
                payload = json.loads(raw)
                text = payload.get('text', '') if isinstance(payload, dict) else ''
            except (json.JSONDecodeError, AttributeError, TypeError):
                text = ''
            if text:
                print(text)
            else:
                print(raw, end='')
            return code
        return _forward('refactory_dsh.console', argv)
    if argv and argv[0] == "projects":
        return _forward("refactory_dsh.projects", argv[1:])
    if argv and argv[0] == "graph-op":
        from refactory_dsh.graph_op import main as graph_op_main
        return graph_op_main(argv[1:])
    if argv and argv[0] == "package" and len(argv) >= 2:
        if argv[1] == "smoke" and len(argv) >= 3 and "--model" not in argv:
            problem = _smoke_without_a_model(argv[2])
            if problem:
                print(problem, file=sys.stderr)
                return 2
        return _forward("refactory_dsh.registry", argv[1:])

    # Hidden alias: `refactory ceo …` → `refactory run …` with a one-line notice.
    if argv and argv[0] == "ceo":
        print("`refactory ceo` is now `refactory run`", file=sys.stderr)
        argv[0] = "run"

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.verb == "run":
        _say_if_untrusted()
        return cmd_ceo(args)
    if args.verb in ("design", "create", "edit"):
        args.mode = args.verb
        _say_if_untrusted()
        return cmd_ceo(args)
    if args.verb == "optimize":
        forwarded = [args.mode]
        for flag, value in vars(args).items():
            if flag in ("verb", "mode") or value is None:
                continue
            name = f"--{flag.replace('_', '-')}"
            # A switch forwards as itself, and only when it is on; a value-taking
            # option forwards its value.
            if isinstance(value, bool):
                if value:
                    forwarded.append(name)
            elif isinstance(value, list):
                for element in value:
                    forwarded.extend([name, str(element)])
            else:
                forwarded.extend(["--preset" if flag == "edit_preset" else name, str(value)])
        return _forward("refactory_dsh.loop", forwarded)
    if args.verb == "list":
        _say_if_untrusted()
        return cmd_list(args)
    if args.verb == "trust":
        return cmd_trust(args)
    if args.verb == "ui":
        return cmd_ui(args)
    if args.verb == "doctor":
        return cmd_doctor(args)
    if args.verb == "graph":
        from refactory_dsh.code_graph import cli_graph
        return cli_graph(args)
    if args.verb == "playbook":
        from refactory_dsh.playbook_cli import cli_playbook
        return cli_playbook(args)
    if args.verb == "task":
        return _cmd_task(args)
    if args.verb == "mode":
        return _cmd_mode(args)
    if args.verb == "model":
        return _cmd_model(args)
    if args.verb == "pin":
        return _cmd_pin(args)
    if args.verb == "replay-verifier":
        return _cmd_replay_verifier(args)
    if args.verb == "final-eval":
        return _cmd_final_eval(args)
    if args.verb == "package":  # handled before argparse; kept for completeness
        return _forward("refactory_dsh.registry", [])
    parser.error(f"unknown verb {args.verb!r}")  # pragma: no cover - argparse rejects first
    return 2


def _cmd_mode(args: argparse.Namespace) -> int:
    """Mode utilities: card."""
    if args.mode_action == "card":
        from refactory_dsh.nn.contract import Contract

        mode_ref = args.mode_ref
        pkg_dir = Path(mode_ref)
        if pkg_dir.is_dir():
            return _cmd_mode_card_from_path(pkg_dir, args.json)
        return _cmd_mode_card_from_ref(mode_ref, args.json)
    return 2


def _cmd_mode_card_from_path(pkg_dir: Path, as_json: bool) -> int:
    """Generate contract cards for a package directory that may not be installed.

    The folder's code is untrusted (a model may have written it), so it runs behind
    the shield when one is available.  Only JSON crosses back.
    """
    from refactory_dsh.nn.contract import Contract
    from refactory_dsh.paths import person_project

    pkg_dir = pkg_dir.resolve()
    init = pkg_dir / "__init__.py"
    if not init.exists():
        print(
            f"refactory: {pkg_dir} has no __init__.py — not a package directory.",
            file=sys.stderr,
        )
        return 2

    pkg_name = pkg_dir.name
    project = person_project()

    if _should_shield_folder(pkg_dir):
        return _card_from_path_shielded(pkg_dir, pkg_name, project, as_json)
    return _card_from_path_in_process(pkg_dir, pkg_name, project, as_json)


def _should_shield_folder(pkg_dir: Path) -> bool:
    """Whether a folder package should load behind the shield."""
    from refactory_dsh import run_confine
    import os

    if not run_confine._shielded_platform():
        return False
    if os.environ.get(run_confine.SHIELDED_ENV) == "1":
        return False
    if run_confine._opted_out():
        return False
    return True


@contextlib.contextmanager
def _package_folder_importable(pkg_dir: Path) -> Iterator[None]:
    """While held, the folder's parent is among the places packages are imported from, so
    the package in ``pkg_dir`` and the ones beside it are found; as it was afterwards."""
    import refactory_packages

    parent = str(pkg_dir.parent)
    old_path = list(refactory_packages.__path__)
    if parent not in refactory_packages.__path__:
        refactory_packages.__path__.insert(0, parent)
    try:
        yield
    finally:
        refactory_packages.__path__[:] = old_path


def _cards_of(package: Any, pkg_dir: Path) -> list[Any]:
    """The contract card of each of the package's modes; one that cannot be generated is
    said, with its cause first, and left out."""
    from refactory_dsh.nn.contract import Contract

    cards = []
    for mode_cls in package.modes:
        try:
            cards.append(Contract.from_mode(mode_cls, package.name, package_root=pkg_dir))
        except Exception as exc:
            print(
                f"refactory: cannot generate card for {package.name}/{mode_cls.name}: {exc}\n"
                f"If this is a chain mode, its component modes must be importable.\n"
                f"Run from inside the project that holds them, or set REFACTORY_PROJECT.",
                file=sys.stderr,
            )
    return cards


def _card_from_path_shielded(
    pkg_dir: Path, pkg_name: str, project: Path, as_json: bool,
) -> int:
    """Load the package behind the shield and generate cards from stand-in modes."""
    from refactory_dsh import registry, shielded_package, run_confine

    registry.install_workspace(project)

    # The folder stays findable behind the shield until the cards are built: a card reads
    # the Task a mode binds, which may live in this package or beside it. Never findable
    # in this process, which must not import what is in it.
    with shielded_package.also_from(pkg_dir.parent):
        try:
            package = shielded_package.load(pkg_name, project, pkg_dir)
        except run_confine.ConfinementRefused as exc:
            print(f"refactory: {exc}", file=sys.stderr)
            return 2
        except Exception as exc:
            print(
                f"refactory: cannot load package at {pkg_dir}: {exc}\n"
                f"If this is a chain package, its component modes must be importable.\n"
                f"Run from inside the project that holds them, or set REFACTORY_PROJECT.",
                file=sys.stderr,
            )
            return 2
        cards = _cards_of(package, pkg_dir)
    if not cards:
        return 2
    if as_json:
        print(json.dumps([c.to_dict() for c in cards], indent=2))
    else:
        print("\n\n".join(c.to_plain() for c in cards))
    return 0


def _card_from_path_in_process(
    pkg_dir: Path, pkg_name: str, project: Path, as_json: bool,
) -> int:
    """Load the package in process (opted out, or on a platform with no shield)."""
    from refactory_dsh.nn.package import Package
    from refactory_dsh import registry

    import importlib

    registry.install_workspace(project)

    with _package_folder_importable(pkg_dir):
        try:
            mod_name = f"refactory_packages.{pkg_name}"
            for key in list(sys.modules):
                if key == mod_name or key.startswith(mod_name + "."):
                    del sys.modules[key]
            module = importlib.import_module(mod_name)
        except Exception as exc:
            print(
                f"refactory: cannot load package at {pkg_dir}: {exc}\n"
                f"If this is a chain package, its component modes must be importable.\n"
                f"Run from inside the project that holds them, or set REFACTORY_PROJECT.",
                file=sys.stderr,
            )
            return 2

        package = getattr(module, "PACKAGE", None)
        if not isinstance(package, Package):
            print(
                f"refactory: {pkg_dir} does not declare PACKAGE = Package(...)",
                file=sys.stderr,
            )
            return 2
        cards = _cards_of(package, pkg_dir)
    if not cards:
        return 2
    if as_json:
        print(json.dumps([c.to_dict() for c in cards], indent=2))
    else:
        print("\n\n".join(c.to_plain() for c in cards))
    return 0


def _cmd_mode_card_from_ref(mode_ref: str, as_json: bool) -> int:
    """Generate a contract card from a <package>/<name> reference."""
    from refactory_dsh.nn.contract import Contract
    from refactory_dsh.nn.package import split
    from refactory_dsh import registry

    try:
        package_name, mode_name = split(mode_ref)
    except Exception:
        print(
            f"refactory: {mode_ref!r} is not a valid mode identifier.\n"
            f"A mode is <package>/<name>, e.g. game24/solve.\n"
            f"Run `refactory list` to see available modes.",
            file=sys.stderr,
        )
        return 2
    from refactory_dsh.paths import person_project
    project = person_project()
    try:
        package = registry.load(package_name, project)
        mode_cls = package.mode(mode_name)
    except Exception as exc:
        print(
            f"refactory: cannot load mode {mode_ref!r}: {exc}\n"
            f"Check that the package is installed and the mode name is correct.\n"
            f"Run `refactory list` to see available modes.",
            file=sys.stderr,
        )
        return 2
    pkg_root = registry.where(package_name, project)
    contract = Contract.from_mode(mode_cls, package_name, package_root=pkg_root)
    if as_json:
        print(contract.to_json())
    else:
        print(contract.to_plain())
    return 0


def _cmd_task(args: argparse.Namespace) -> int:
    """Task utilities: check, from."""
    if args.task_action == "check":
        from refactory_dsh.task_check import cli_main

        check_argv = [args.task_ref]
        if args.json:
            check_argv.append("--json")
        if args.items is not None:
            check_argv += ["--items", str(args.items)]
        if args.part:
            check_argv += ["--part", args.part]
        if args.cases:
            check_argv += ["--cases", args.cases]
        if args.project:
            check_argv += ["--project", args.project]
        return cli_main(check_argv)
    if args.task_action == "from":
        from refactory_dsh.task_from import run_from_args
        return run_from_args(args)
    print("usage: refactory task {check,from}", file=sys.stderr)
    return 2


# Sync with @deepseek-ai/dsh-llm-deepseek DEFAULT_MODELS (lib/index.js).
KNOWN_MODELS: dict[str, tuple[str, ...]] = {
    "deepseek-official": (
        "deepseek-flash",
        "deepseek-v4-pro",
    ),
}


def _warn_unknown_model(provider: str, model: str) -> None:
    """Warn when the model is not in a provider's known catalogue.

    The catalogue is advisory — new models appear — so this warns rather than
    refuses.
    """
    known = KNOWN_MODELS.get(provider)
    if known is None or model in known:
        return
    names = ", ".join(known)
    print(
        f"refactory: warning: model {model!r} is not in {provider}'s known list "
        f"({names}); runs will fail if the provider doesn't have it",
        file=sys.stderr,
    )


def _trusted_projects_declaring(provider: str) -> list[Path]:
    """The workers files of trusted projects that declare ``provider``, as a run started in
    each would resolve it (`worker_config.provider_declarations`); a project whose file
    cannot be read is passed over."""
    from refactory_dsh import worker_config
    from refactory_dsh.trust import trusted

    found: list[Path] = []
    for folder in trusted():
        try:
            declarations = worker_config.provider_declarations(Path(folder))
        except ValueError:
            continue
        source = declarations["sources"].get(provider)
        if source and Path(source).parent == Path(folder).expanduser().resolve() \
                and Path(source) not in found:
            found.append(Path(source))
    return found


def _cmd_model(args: argparse.Namespace) -> int:
    """Store or show the one model choice (dm-258)."""
    from refactory_dsh import dsh_profile

    path = dsh_profile.model_choice_path()
    if args.model_action == "set":
        from refactory_dsh.model import undefined_provider_refusal

        # A provider no run can use is refused before it is stored: storing it would make
        # every later run fail at DSH's NO_ADAPTER, and `doctor` call it ok.
        refusal = undefined_provider_refusal(str(args.provider).strip())
        declared_in = _trusted_projects_declaring(str(args.provider).strip()) if refusal else []
        if refusal and not declared_in:
            print(f"refactory: {refusal} Nothing was stored.", file=sys.stderr)
            return 1
        if declared_in:
            # Declared by a trusted project's file, not the one read here: runs started in
            # that project can use it, runs started here cannot.
            print(f"refactory: note: {args.provider} is declared only in "
                  f"{', '.join(str(path) for path in declared_in)}, so only runs started in "
                  f"{'that project' if len(declared_in) == 1 else 'those projects'} can use it",
                  file=sys.stderr)
        try:
            choice = dsh_profile.model_choice_write(args.provider, args.model)
        except (ValueError, OSError) as exc:
            print(f"refactory: {exc}", file=sys.stderr)
            return 1
        _warn_unknown_model(args.provider, args.model)
        print(f"refactory: runs now use {choice['provider']}/{choice['model']} (stored in {path})")
        return 0
    choice = dsh_profile.stored_model_choice()
    if not choice["provider"]:
        print(f"refactory: {dsh_profile.NO_MODEL_CHOICE_MESSAGE}", file=sys.stderr)
        return 1
    print(json.dumps({**choice, "stored_in": str(path)}, indent=2))
    return 0


def _cmd_pin(args: argparse.Namespace) -> int:
    """Manage driver pins: list and prune."""
    from refactory_dsh import pin

    action = getattr(args, "pin_action", None)
    if action == "list":
        pins = pin.list_pins()
        if not pins:
            print("no pins")
            return 0
        for entry in pins:
            commit = entry.get("commit", "?")[:12]
            created = entry.get("created", "?")
            driver = entry.get("driver_checkout", "?")
            runs = entry.get("runs", [])
            print(f"  {commit}  created {created}  driver {driver}  runs {len(runs)}")
        return 0
    if action == "prune":
        pruned = pin.prune_pins()
        if pruned:
            for sha in pruned:
                print(f"  pruned {sha[:12]}")
        else:
            print("nothing to prune")
        return 0
    print("usage: refactory pin {list,prune}", file=sys.stderr)
    return 2


def _read_facts(run_dir: Path) -> dict:
    """The run's facts (its check command among them), or ``{}`` when none are readable."""
    try:
        found = json.loads((run_dir / "facts.json").read_text())
    except (OSError, ValueError):
        return {}
    return found if isinstance(found, dict) else {}


def _replay_probe_results(run_dir: Path, repo_root: Path, report: str, commit: str | None) -> str:
    """Rerun the probe files the replayed verifier wrote, in a scratch clone at the commit.

    The probes move from the verifier's checkout to ``run_dir/reviews/probes``; the table
    goes to ``run_dir/reviews/probe-results.md`` and is returned.
    """
    import shutil
    import tempfile

    from refactory_dsh import clones, probe_rerun, worktree

    written = repo_root / probe_rerun.PROBES
    probes = run_dir / probe_rerun.PROBES
    shutil.rmtree(probes, ignore_errors=True)
    if written.is_dir():
        shutil.copytree(written, probes)
        shutil.rmtree(written, ignore_errors=True)
        if not any(written.parent.iterdir()):
            written.parent.rmdir()
    try:
        rev = commit or worktree.git(repo_root, "rev-parse", "HEAD").strip()
        found = worktree.recorded(run_dir)
        base = found.base if found is not None else f"{rev}~1"
        with tempfile.TemporaryDirectory(prefix="refactory-probe-rerun-") as scratch:
            checkout = Path(scratch) / "repo"
            clones.clone_shared(repo_root, checkout, rev)
            # The check's interpreter: the clone has no environment of its own, so it is
            # looked up in the verifier's checkout and then the repository's main checkout.
            facts = _read_facts(run_dir)
            roots = [repo_root]
            try:
                common = worktree.git(repo_root, "rev-parse", "--path-format=absolute",
                                      "--git-common-dir").strip()
                roots.append(Path(common).parent)
            except (ValueError, OSError):
                pass
            results = probe_rerun.run_probes(probes, checkout, report, base=base,
                                             reset=probe_rerun.reset_checkout,
                                             check=str(facts.get("check") or ""), roots=roots)
    except (ValueError, OSError) as exc:  # WorkspaceError is a ValueError
        return f"# Probe results\n\nThe probes could not be rerun: {exc}\n"
    return probe_rerun.write_results(run_dir, results)


def _replay_verifier_checkout(run_dir: Path, commit: str | None) -> tuple[Path, Path]:
    """A throwaway worktree for a replayed verifier: ``(checkout, repository to remove it from)``.

    Always a new temporary worktree, never the run's own: the verifier reverts hunks with
    ``git apply --reverse`` and restores files with ``git checkout HEAD -- <file>``, which
    in the run's worktree would discard a builder's uncommitted work and could leave hunks
    reverted if it died midway -- as the graph's verifier gets a clone for. The commit is
    ``--commit``, else the head the run recorded. Raises ``ValueError`` when there is no
    repository or no commit to check out.
    """
    import subprocess

    source: Path | None = None
    head: str | None = None
    record = run_dir / ".refactory" / "worktree.json"
    if record.is_file():
        try:
            data = json.loads(record.read_text())
        except (OSError, ValueError) as exc:
            raise ValueError(f"{record} cannot be read: {exc}") from exc
        if data.get("path") and Path(data["path"]).is_dir():
            source = Path(data["path"])
        head = data.get("head") or None
    if source is None:
        found = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True,
                               text=True, timeout=10, cwd=str(Path.cwd()))
        if found.returncode != 0:
            raise ValueError("no git repository: run from the target, or replay a run "
                             "that recorded its worktree")
        source = Path(found.stdout.strip())
    if not commit and not head:
        # No head recorded: the commit the run's worktree is at now.
        current = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"],
                                 capture_output=True, text=True, timeout=10)
        head = current.stdout.strip() if current.returncode == 0 else None
    target = commit or head
    if not target:
        raise ValueError("no commit to check out: give --commit")
    from refactory_dsh import detached_worktree

    checkout = detached_worktree.add(source, target, prefix="refactory-replay-verifier-")
    return checkout, source


def _cmd_replay_verifier(args: argparse.Namespace) -> int:
    """Replay the verifier on an existing run directory and a commit.

    The verifier runs in a temporary worktree of ``--commit`` (else the run's recorded
    head), with the same prompt and workspace setup as the graph's verifier node; the
    report goes to stdout and the worktree is removed. The run's own worktree is never
    touched (`_replay_verifier_checkout`).
    """
    import subprocess

    run_flag = getattr(args, "run_flag", None)
    run_dir_flag = getattr(args, "run_dir_flag", None)
    run_dir_str = run_flag or run_dir_flag
    if not run_dir_str:
        print("refactory: replay-verifier needs --run <dir>", file=sys.stderr)
        return 2
    if run_dir_flag and not run_flag:
        print("refactory: --run-dir is deprecated; use --run <dir>",
              file=sys.stderr)
    run_dir = Path(run_dir_str).resolve()
    if not run_dir.is_dir():
        print(f"refactory: run directory not found: {run_dir}", file=sys.stderr)
        return 1

    brief_path = run_dir / "brief.json"
    if not brief_path.is_file():
        print(f"refactory: brief.json not found in {run_dir}", file=sys.stderr)
        return 1

    commit = args.commit
    temp_worktree = None
    git_source = None

    try:
        try:
            temp_worktree, git_source = _replay_verifier_checkout(run_dir, commit)
        except (ValueError, OSError, subprocess.SubprocessError) as exc:
            print(f"refactory: {exc}", file=sys.stderr)
            return 1
        repo_root = temp_worktree

        # ── read brief and build context for the verifier prompt ──
        brief_data = json.loads(brief_path.read_text())
        brief_text = brief_data.get("brief", "")

        # Read the diff
        diff_path = run_dir / "changes.diff"
        diff_text = diff_path.read_text() if diff_path.is_file() else ""

        # Read corrections from the intent ledger
        corrections = ""
        ledger_path = run_dir / "intent-ledger.md"
        if ledger_path.is_file():
            from refactory_dsh.design_ops import gate_corrections_due
            _approval, due = gate_corrections_due(run_dir)
            if due:
                corrections = "\n\n".join(f"- {text}" for _, text in due)

        # Build the requirements_and_corrections fact
        parts: list[str] = []
        if brief_text:
            parts.append(f"## Requirements from the brief\n{brief_text}")
        if corrections:
            parts.append(f"## Gate corrections\n{corrections}")
        req_and_corr = "\n\n".join(parts) if parts else "(no requirements)"

        # Build the verification methods fact
        from refactory_dsh.verification import (
            DESIGN_VERIFIER_PROMPT, DESIGN_VERIFIER_TIMEOUT_S,
            verification_methods,
        )
        methods = verification_methods("repository_change")

        # Fill the template variables in the prompt
        import re as _re

        values = {
            "artifact": str(repo_root),
            "change": f"The diff is in changes.diff ({len(diff_text)} bytes).",
            "brief": brief_text,
            "requirements_and_corrections": req_and_corr,
            "verification_methods": methods,
        }

        def _fill(match: _re.Match[str]) -> str:
            key = match.group(1).strip()
            return str(values[key]) if key in values else match.group(0)

        prompt = _re.sub(
            r"\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}", _fill, DESIGN_VERIFIER_PROMPT,
        )

        # ── invoke the verifier's model session ──
        from refactory_dsh.model import DshModelClient
        from refactory_dsh.nn import RunContext

        # The route as a design run settles it: flags over the environment, the project
        # file and the stored choice, then completed or refused (`require_route`).
        from refactory_dsh.interactive import require_route
        from refactory_dsh.model import ModelChoiceError

        route = {key: value for key, value in (
            ("provider", args.provider), ("model", args.model), ("effort", args.effort)) if value}
        try:
            context = require_route(DshModelClient(
                timeout_s=DESIGN_VERIFIER_TIMEOUT_S, project=repo_root, **route,
            ).context())
        except ModelChoiceError as exc:
            print(f"refactory: {exc}", file=sys.stderr)
            return 1
        client = DshModelClient(**context)

        # Create a RunContext with the run directory as the work directory
        ctx = RunContext(run_dir)

        # Copy the reads the verifier expects into the cwd if not present
        for read_file in ("brief.json", "changes.diff"):
            src = run_dir / read_file
            dst = repo_root / read_file
            if src.is_file() and not dst.exists():
                import shutil as _shutil
                _shutil.copy2(str(src), str(dst))

        print(f"Replaying verifier on {run_dir} (worktree: {repo_root})...",
              file=sys.stderr)
        print(f"Timeout: {DESIGN_VERIFIER_TIMEOUT_S}s", file=sys.stderr)

        output = client.complete(prompt, workdir=run_dir, cwd=repo_root)

        # Write reviews/verification.md into the run directory
        report_path = run_dir / "reviews" / "verification.md"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(output)

        # Print the report to stdout
        print(output)

        # ── rerun the verifier's probe files ──
        print(_replay_probe_results(run_dir, repo_root, output, commit))
        return 0

    finally:
        if temp_worktree is not None and git_source is not None:
            # Removed from the repository it was added to, which is not necessarily
            # the one the command was started in.
            from refactory_dsh import detached_worktree

            detached_worktree.remove(git_source, temp_worktree)


def _cmd_final_eval(args: argparse.Namespace) -> int:
    """Run only the final test evaluation on a stopped or killed run."""
    import subprocess as _subprocess

    flag = getattr(args, "run_dir_flag", None)
    positional = getattr(args, "run_dir", None)
    run_dir_str = flag or positional
    if not run_dir_str:
        print("refactory: final-eval needs --run <dir>", file=sys.stderr)
        return 2
    if positional and not flag:
        print("refactory: the positional run directory is deprecated; use --run <dir>",
              file=sys.stderr)
    run_dir = Path(run_dir_str).resolve()
    if not run_dir.is_dir():
        print(f"refactory: run directory not found: {run_dir}", file=sys.stderr)
        return 1

    config_path = run_dir / "config.json"
    if not config_path.is_file():
        print(f"refactory: config.json not found in {run_dir}", file=sys.stderr)
        return 1

    from refactory_dsh.loop.config import LoopConfig
    config_data = json.loads(config_path.read_text())
    config = LoopConfig.from_dict(config_data)

    if not args.force:
        recorded_commit = None
        report_path = run_dir / "report.json"
        if report_path.is_file():
            try:
                report_data = json.loads(report_path.read_text())
                recorded_commit = (report_data.get("run_record") or {}).get("git", {}).get("commit")
            except (OSError, json.JSONDecodeError):
                pass
        if recorded_commit is None:
            print(
                "refactory: the run did not record a code commit; "
                "pass --force to run anyway",
                file=sys.stderr,
            )
            return 1
        try:
            result = _subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True, text=True, timeout=10,
            )
            current_commit = result.stdout.strip() if result.returncode == 0 else None
        except (OSError, _subprocess.TimeoutExpired):
            current_commit = None
        if current_commit is None:
            print(
                "refactory: cannot determine current checkout commit; "
                "pass --force to run anyway",
                file=sys.stderr,
            )
            return 1
        if current_commit != recorded_commit:
            print(
                f"refactory: code commit mismatch — "
                f"run recorded {recorded_commit[:12]}…, "
                f"current checkout is {current_commit[:12]}…; "
                f"pass --force to run anyway",
                file=sys.stderr,
            )
            return 1

    if args.test_passes > 0:
        config_data["test_passes"] = args.test_passes
        config = LoopConfig.from_dict(config_data)

    config = LoopConfig.from_dict({**config.to_dict(), "resume": True})
    mode_id = config_data.get("mode", "")
    if not mode_id:
        print("refactory: no mode in config.json", file=sys.stderr)
        return 1

    from refactory_dsh.loop import Loop

    try:
        loop = Loop(mode_id, config, project=Path("."))
    except Exception as exc:  # noqa: BLE001
        print(f"refactory: could not create loop: {exc}", file=sys.stderr)
        return 1

    from refactory_dsh.outerloop import Run

    loop.init()
    run = Run(_loop=loop)

    if config.val_gate:
        from refactory_dsh.control import PERSON_STOP
        loop.bound = PERSON_STOP  # noqa: SLF001
        state = loop._strategy_state  # noqa: SLF001
        state.pop("final_evaluation", None)
        loop._finish_gated_search(run)  # noqa: SLF001
    else:
        print("refactory: this run has no val_gate; no final evaluation to run",
              file=sys.stderr)
        return 1

    report = loop.report()
    report_path = run_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2, default=str))

    strategy_report = report.get("strategy_report") or {}
    status = strategy_report.get("test_eval", "not_run")
    print(f"final evaluation: {status}")
    for key in ("baseline_test", "best_test", "final_test"):
        value = strategy_report.get(key)
        if value is not None:
            print(f"  {key}: {value:.4f}")
    stats = strategy_report.get("test_statistics")
    if stats:
        for phase, data in stats.items():
            if isinstance(data, dict) and "mean" in data:
                ci = f"[{data.get('ci_low', '?'):.4f}, {data.get('ci_high', '?'):.4f}]"
                print(f"  {phase}: mean={data['mean']:.4f} CI={ci}")
    return 0


if __name__ == "__main__":  # pragma: no cover - the entry point
    raise SystemExit(main())
