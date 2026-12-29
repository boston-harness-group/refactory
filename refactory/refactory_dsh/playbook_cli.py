"""``refactory playbook``: query, verify, render, propose, feedback and eval.

Each subcommand prints plain text on stdout. The root is ``--root``, else the git top
level of the current folder (`playbook_items.find_root`); outside git the command exits 2.
Exit codes: verify 1 on any failure; ``render --check`` 1 on drift; query 2 without
paths; propose 2 on a commit that is not a merged PR; eval 2 without ``--model`` and 1
when it refuses.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _root(args: argparse.Namespace) -> Path:
    from refactory_dsh.playbook_items import find_root

    given = getattr(args, "root", "") or ""
    return find_root(Path(given)) if given else find_root()


def _query(args: argparse.Namespace, root: Path) -> int:
    from refactory_dsh.playbook_items import default_base
    from refactory_dsh.playbook_query import changed_paths, format_result, query

    paths = list(args.paths or [])
    if args.changed is not None:
        try:
            paths += changed_paths(root, args.changed or default_base(root))
        except ValueError as error:
            print(f"refactory playbook query: {error}", file=sys.stderr)
            return 2
    if not paths:
        if args.changed is not None:
            print("No changed paths; give the paths you are about to change.")
            return 0
        print("refactory playbook query: give the paths you will change, or --changed [BASE]",
              file=sys.stderr)
        return 2
    print(format_result(query(root, paths, phase=args.phase, limit=args.limit,
                              graph=args.graph or None)), end="")
    return 0


def _verify(args: argparse.Namespace, root: Path) -> int:
    from refactory_dsh.playbook_items import default_base
    from refactory_dsh.playbook_verify import format_report, stamp, verify

    if args.stamp:
        try:
            written = stamp(root, list(args.stamp), base=args.base or default_base(root))
        except ValueError as exc:
            print(f"refactory playbook verify: {exc}", file=sys.stderr)
            return 1
        for path in written:
            print(f"stamped {path.relative_to(root).as_posix()}")
        return 0
    report = verify(root)
    print(format_report(report), end="")
    return 0 if report.ok else 1


def _render(args: argparse.Namespace, root: Path) -> int:
    from refactory_dsh import playbook_render

    try:
        if args.check:
            problems = playbook_render.check(root)
            for problem in problems:
                print(problem)
            if not problems:
                print("The rule copies match their area guides.")
            return 1 if problems else 0
        written = playbook_render.write(root)
    except ValueError as exc:
        print(f"refactory playbook render: {exc}", file=sys.stderr)
        return 1
    for path in written:
        print(f"wrote {path.relative_to(root).as_posix()}")
    if not written:
        print("The rule copies were already current.")
    return 0


def _propose(args: argparse.Namespace, root: Path) -> int:
    from refactory_dsh.playbook_propose import NotAMergedPR, propose

    try:
        print(propose(root, args.sha, add=args.add, feedback=args.feedback), end="")
    except NotAMergedPR as exc:
        print(f"refactory playbook propose: {exc}", file=sys.stderr)
        return 2
    return 0


def _feedback(args: argparse.Namespace, root: Path) -> int:
    from refactory_dsh import playbook_feedback
    from refactory_dsh.playbook_items import load_bank

    if args.clear:
        cleared = playbook_feedback.clear(root, args.id or None)
        print(f"cleared {', '.join(cleared) or 'nothing'}")
        return 0
    if not args.id:
        print("refactory playbook feedback: name the lesson", file=sys.stderr)
        return 2
    lessons, _problems = load_bank(root)
    if args.id not in {lesson.id for lesson in lessons}:
        print(f"refactory playbook feedback: no lesson {args.id!r} in the bank", file=sys.stderr)
        return 2
    counts = playbook_feedback.record(root, args.id, helpful=bool(args.helpful))
    print(f"{args.id}: {counts['helpful']} helpful, {counts['harmful']} harmful (local; "
          f"fold with uv run refactory playbook propose <sha> --feedback)")
    return 0


def _eval(args: argparse.Namespace, root: Path) -> int:
    from refactory_dsh import playbook_eval

    if not (args.model or "").strip():
        print("refactory playbook eval: give --model (the evaluation calls a model)", file=sys.stderr)
        return 2
    try:
        agent = playbook_eval.model_agent(args.model, args.provider)
    except playbook_eval.EvalRefused as exc:
        print(f"refactory playbook eval: {exc}", file=sys.stderr)
        return 1
    shas = list(args.commit or []) or playbook_eval.recent_prs(root, args.last)
    runner = playbook_eval.pytest_runner()
    cases = playbook_eval.select_cases(root, shas, run_tests=runner)
    conditions = tuple(args.condition or playbook_eval.CONDITIONS)
    report = playbook_eval.run_eval(root, cases, conditions=conditions, seeds=args.seeds,
                                    agent_fn=agent, run_tests=runner, backend="dsh")
    print(playbook_eval.format_summary(report), end="")
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


_HANDLERS = {"query": _query, "verify": _verify, "render": _render, "propose": _propose,
             "feedback": _feedback, "eval": _eval}


def cli_playbook(args: argparse.Namespace) -> int:
    try:
        root = _root(args)
    except LookupError as exc:
        print(f"refactory playbook: {exc}", file=sys.stderr)
        return 2
    return _HANDLERS[args.playbook_command](args, root)
