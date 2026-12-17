"""The package check's evidence for a claim-driven tool (C56).

A tool driven by a claim -- a bug report, a defect, a feature request -- names the input
that carries it as the strategy's ``claim``, which the strategy review adopts into
``brief.json``. For such a tool the package check asks for two things beside the smoke:

- **The before-run.** The smoke on the brief's samples keeps
  ``result/claim-before.json`` (`outcomes.record_claim`) showing the claim held on the
  original, checked by the tool itself before it changed anything (`check_before`). Without
  it a fix certifies nothing: a report that does not reproduce gets "fixed".
- **The claim already satisfied.** The mode runs once more on the same samples, copied,
  with the platform telling the before-check the claim no longer holds
  (`outcomes.PROBE_ENV`). It must end with the honest result, "not reproducible"
  (`outcomes.not_reproducible`), keep no after-run and change nothing; when its
  reproduction was GIVEN (`given_reproduction`: its before-check ran a file the platform
  copied in as one of the mode's inputs, or a copy of one), it must also call no model,
  so it runs before any paid agent call (`run_satisfied`). Any other check (one an agent
  or the mode wrote) may come after an agent; the honest result is still required. A
  before-check that said "holds" without running anything (a placebo) is a finding.
  Only agent nodes' calls are counted, from the run's own records: a call an op makes
  to a model API itself is not seen, and a mode could hide one (a cost, never a verdict).
- **The checks are the tool's own.** Under the package check, `outcomes` signs the claim
  files (`outcomes.KEY_ENV`): one written by hand is refused. A deterministic before-run
  (and after-run, while its folder is there) is run again and must agree; one that
  cannot be run again is advice for the reviewers (`hygiene.advise`), not a refusal.

Both are typed findings (`Finding`), repaired by the builder like the empty-input run's.
A tool with no ``claim`` is not asked.
"""
from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from refactory_dsh import outcomes

#: The receipt of the "claim already satisfied" run.
RECEIPT = "claim-check.json"

#: Written by ``check_before`` when the claim was model-judged (no deterministic check
#: stood behind it). ``run_satisfied`` reads this rather than the main receipt, so the
#: two never race on ``RECEIPT``.
REVIEW_MARKER = "claim-review.json"


class Finding(ValueError):
    """The mode's claim evidence is missing or wrong: a repairable code finding, typed."""

    def __init__(self, receipt: dict[str, Any]):
        self.receipt = receipt
        super().__init__(f"claim evidence check: {receipt.get('reason')}")


def claim_knob(ctx: Any) -> str:
    """The input that carries the tool's claim, as the strategy named it, or ''."""
    brief = ctx.read_json("brief.json", {}) or {}
    return str(brief.get("claim") or "").strip()


def _kept(workdir: Path, name: str) -> list[Path]:
    """Every ``result/<name>`` a run kept in its own folders (its own or a data pass's),
    never one inside its copies of the input."""
    return sorted(path for path in Path(workdir).rglob(f"{outcomes.RESULT_DIR}/{name}")
                  if "input-copies" not in path.relative_to(workdir).parts)


def _verdict(path: Path) -> str:
    import json

    try:
        return str(json.loads(path.read_text()).get("verdict") or "")
    except (OSError, ValueError, AttributeError):
        return ""


def new_key() -> str:
    """A key for one package check's runs of the mode (`outcomes.KEY_ENV`)."""
    import secrets

    return secrets.token_hex(16)


def _hand_written(paths: list[Path], key: str) -> list[str]:
    """The claim files among ``paths`` that `outcomes` did not write under ``key``."""
    import json

    found = []
    for path in paths:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict) or not outcomes.signed_by(data, key):
            found.append(path.name)
    return found


def _original_of(invocation: dict[str, Any], copies: Path, knob: str) -> Path:
    """The input copy (``copies/knob-<k>``) the check's folder was made from (see
    `_redirect_to_immutable`): the claim's own unless another shares more top-level
    entries with the folder as it was when the check ran."""
    own = copies / f"knob-{knob}"
    listing = {str(name) for name in (invocation.get("listing") or ())}
    if not listing or not copies.is_dir():
        return own

    def shared(copy: Path) -> int:
        try:
            return len(listing & {entry.name for entry in copy.iterdir()})
        except OSError:
            return -1

    best, best_score = own, shared(own) if own.is_dir() else -1
    for copy in sorted(copies.glob("knob-*")):
        score = shared(copy)
        if copy.is_dir() and score > best_score:
            best, best_score = copy, score
    return best


def _redirect_to_immutable(invocation: dict[str, Any], smoke_workdir: Path,
                           knob: str) -> dict[str, Any]:
    """Replace a mutable worktree cwd (and matching command arguments) with the immutable
    input copy or the claim-time snapshot, so the re-run sees the state the claim was
    recorded on, not the agent's patches.

    When both ``input-copies/knob-<k>`` and ``claim-baseline`` exist, the redirect target
    is a merged scratch directory: the input copy plus any files the mode added before the
    claim (present in baseline but absent from the input copy).  Files that exist in the
    input copy are never overwritten by baseline versions.

    The script files the check ran (``invocation["files"]``, kept by
    `outcomes.run_script` while they existed) are added the same way: a check the mode
    wrote in a throwaway copy it has since removed still runs, on the original files.

    The original is the input the check's folder was copied from: the input copy whose
    top-level entries best match the folder's (``invocation["listing"]``), which need not
    be the claim's own input (D2: the claim names the defect report, the check runs in a
    copy of the repository). The claim's input is kept on a tie."""
    import shutil

    old_cwd = str(invocation.get("cwd") or "")
    input_copy = _original_of(invocation, smoke_workdir / "input-copies", knob)
    baseline = smoke_workdir / "claim-baseline"
    kept = {str(rel): str(text) for rel, text in (invocation.get("files") or {}).items()
            if isinstance(text, str) and not Path(str(rel)).is_absolute()
            and ".." not in Path(str(rel)).parts}
    missing = {rel: text for rel, text in kept.items() if not (input_copy / rel).exists()}

    if input_copy.is_dir() and (baseline.is_dir() or missing):
        merged = smoke_workdir / "merged-claim" / input_copy.name
        if not merged.is_dir():
            shutil.copytree(str(input_copy), str(merged))
            for src in (baseline.rglob("*") if baseline.is_dir() else ()):
                if not src.is_file():
                    continue
                rel = src.relative_to(baseline)
                dst = merged / rel
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            for rel, text in missing.items():
                dst = merged / rel
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_text(text, encoding="utf-8")
        new_cwd = str(merged)
    elif input_copy.is_dir():
        new_cwd = str(input_copy)
    elif baseline.is_dir():
        new_cwd = str(baseline)
    else:
        return invocation

    if new_cwd == old_cwd:
        return invocation
    invocation = {**invocation, "cwd": new_cwd}
    cmd = invocation.get("cmd")
    if old_cwd and outcomes._in_worktrees(old_cwd) and isinstance(cmd, list):
        invocation["cmd"] = [arg.replace(old_cwd, new_cwd) if old_cwd in arg else arg
                             for arg in cmd]
    return invocation


#: The least time a kept check gets when it is run again: the limit it always had.
RERUN_FLOOR_S = 300


def _rerun(invocation: dict[str, Any], workdir: Path, *, tools: bool = False,
           smoke_elapsed_s: float | None = None,
           smoke_timeout_s: float | None = None) -> dict[str, Any] | None:
    """The kept check run again, in a sandbox as the smoke ran it (`outcomes.rerun`).

    ``smoke_elapsed_s`` and ``smoke_timeout_s`` (the sample run's own, from its receipt)
    scale the time limit: five times what the sample run took, at most the longest one
    smoke may take (`sandbox.smoke_wall_s`), and never less than 300 s, the limit when
    either is not given.
    """
    import json
    import os

    from refactory_dsh import sandbox

    timeout = RERUN_FLOOR_S
    if smoke_elapsed_s is not None and smoke_timeout_s is not None:
        backstop = sandbox.smoke_wall_s(int(smoke_timeout_s))
        timeout = int(max(RERUN_FLOOR_S, min(5 * smoke_elapsed_s, backstop)))

    code = ("import json\nfrom refactory_dsh import outcomes\n"
            f"run = outcomes.rerun({invocation!r}, inactivity_s=120)\n"
            "print(json.dumps(run.to_json() if run else None))\n")
    workdir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    inv_cwd = str(invocation.get("cwd") or "")
    if inv_cwd:
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{inv_cwd}:{existing}" if existing else inv_cwd
    # A check may start a JVM (a Maven build): it keeps its caches and temporary files in
    # this folder and reads no settings of the person's, as the run's own did
    # (`run_confine._jvm_environment`). As in the smoke, the check of a package that
    # declares tools of its own (``tools``) has no address-space cap, which a JVM cannot
    # start under (`sandbox.smoke`); any other keeps both caps.
    from refactory_dsh import run_confine

    (workdir / "tmp").mkdir(exist_ok=True)
    result = sandbox.run_sandboxed(
        code, workdir=workdir, env=env, timeout_s=timeout,
        forwarded=run_confine._jvm_environment(workdir / "tmp", workdir / "cache"),
        address_space=not tools)
    try:
        return json.loads((result.stdout or "").strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


#: How the reviewers' advice (`hygiene.ADVICE`) marks a claim no test or script checked:
#: the review prompt (`create.PACKAGE_VIEW_NOTE`) tells the reviewers what to do with it.
REVIEW_MARK = "REVIEW:"


def check_before(ctx: Any, *, key: str = "") -> list[str]:
    """After a passing smoke: the run kept, through `outcomes`, a before-run showing the
    claim held on the brief's sample, and a deterministic check of it says the same when
    run again (the after-run too, while its folder is there). Raises `Finding` for what
    is sure; returns advice for what is not (a check that cannot be run again)."""
    knob = claim_knob(ctx)
    if not knob:
        return []
    smoke = ctx.read_json("smoke.json", {}) or {}
    workdir = Path(str(smoke.get("workdir") or ""))
    befores = _kept(workdir, f"claim-{outcomes.BEFORE}.json") if smoke.get("workdir") else []
    afters = _kept(workdir, f"claim-{outcomes.AFTER}.json") if befores else []
    advice: list[str] = []
    reason = ""
    judged_by_model = False
    by_hand = _hand_written([*befores, *afters, *_kept(workdir, outcomes.VERDICT_FILE)],
                            key) if key else []
    if not befores:
        reason = (f"the mode acts on the claim in `{knob}`, but its run on the brief's sample "
                  f"kept no before-run: check the claim on the original before changing "
                  f"anything, and keep it (`outcomes.record_claim(..., outcomes.BEFORE, ...)` "
                  f"writes {outcomes.RESULT_DIR}/claim-{outcomes.BEFORE}.json)")
    elif by_hand:
        reason = (f"{', '.join(sorted(set(by_hand)))} were not written by `outcomes`: keep "
                  "the claim's checks with `outcomes.record_claim` and `not_reproducible` only")
    else:
        runs = [outcomes.read_claim(path.parent.parent, outcomes.BEFORE) for path in befores]
        holding = [run for run in runs if run is not None and run.holds and not run.crashed]
        if not holding:
            run = runs[0]
            why = ("its check crashed: " + run.detail if run is not None and run.crashed
                   else "the claim did not hold: " + (run.detail if run else "unreadable"))
            reason = (f"the mode's before-run on the brief's sample does not show the claim "
                      f"in `{knob}` holding ({why}); the sample's claim must reproduce before "
                      f"a change is evidence of anything")
        elif all(ran_nothing(run) and not run.detail.strip() for run in holding):
            reason = (f"the mode's before-run says the claim in `{knob}` holds having run "
                      "nothing and kept no evidence (no invocation, no output, no detail): "
                      "check the claim with a test or a script and record BEFORE with "
                      "`outcomes.record_claim`")
        elif all(ran_nothing(run) for run in holding) and any(
                run is not None and run.deterministic
                for run in (outcomes.read_claim(path.parent.parent, outcomes.AFTER)
                            for path in afters)):
            reason = (f"the mode's before-run says the claim in `{knob}` holds having run "
                      "nothing (no test, no script, no output), while its after-run is a "
                      "test or a script: a placebo. Record BEFORE with that same check on "
                      "the original")
        else:
            reason, advice = _confirm(ctx, holding[0], afters, knob,
                                        smoke_workdir=workdir,
                                        smoke_elapsed_s=smoke.get("elapsed_s"),
                                        smoke_timeout_s=smoke.get("timeout_s"))
            # No test or script stands behind the before-run (`_confirm` could run nothing
            # again): the claim was judged by a model. It stays advice, marked for the
            # reviewers (`REVIEW_MARK`), who settle it or report it as a finding.
            judged_by_model = not reason and (
                not holding[0].deterministic or not holding[0].invocation)
    if judged_by_model:
        advice = [f"{REVIEW_MARK} {line}" for line in advice]
    receipt = {"claim": knob, "before": [str(path) for path in befores],
               "status": "finding" if reason else "pass", "advice": advice,
               **({"reason": reason} if reason else {}),
               **({"review": True} if judged_by_model else {})}
    if reason:
        raise Finding(receipt)
    if judged_by_model:
        ctx.write_json(REVIEW_MARKER, {"review": True})
    from refactory_dsh import hygiene
    hygiene.advise(ctx, advice)
    return advice


def ran_nothing(run: outcomes.ClaimRun) -> bool:
    """A check of the claim that names nothing it ran and keeps nothing it saw: not a
    test or a script (no invocation), and no output."""
    return not run.deterministic and not run.invocation and not run.output.strip()


#: The files a reproduction is run from, or is: a script, a test, a fix patch.
REPRO_SUFFIXES = (".py", ".sh", ".bash", ".patch", ".diff")


def _sha(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _is_repro_file(path: Path) -> bool:
    """A file a reproduction runs from: a script, a test or a patch by its suffix, or a
    script by its ``#!`` line."""
    try:
        if not path.is_file():
            return False
        if path.suffix in REPRO_SUFFIXES:
            return True
        with open(path, "rb") as handle:
            return handle.read(2) == b"#!"
    except OSError:
        return False


#: Programs that run a file named after them (``python check.py``): the file is what runs.
_INTERPRETER = __import__("re").compile(
    r"^(python[\d.]*|pypy[\d.]*|bash|sh|zsh|dash|node|perl|ruby|Rscript|julia)$")


def _ran(invocation: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """What a kept check ran, as its invocation names it: ``(runs, args, code)``. ``runs``
    are the files that ran as the check (a script's file, or every test path); ``args``
    the other arguments, which may be its data; ``code`` the text given inline
    (``python -c``)."""
    import os
    import shlex

    kind = invocation.get("kind")
    if kind == "tests":
        tokens = [*(invocation.get("args") or ()), *(invocation.get("judge") or ())]
        runs = [str(t).split("::", 1)[0] for t in tokens
                if str(t) and not str(t).startswith("-")]
        return list(dict.fromkeys(runs)), [], []
    if kind != "script":
        return [], [], []
    cmd = invocation.get("cmd") or ""
    try:
        parts = shlex.split(cmd) if isinstance(cmd, str) else [str(c) for c in cmd]
    except ValueError:
        return [], [], [str(cmd)]
    if parts and os.path.basename(parts[0]) == "env":
        parts = [part for part in parts[1:] if "=" not in part or part.startswith("-")]
    runs: list[str] = []
    code: list[str] = []
    rest = parts[1:]
    if parts and not _INTERPRETER.match(os.path.basename(parts[0])):
        runs.append(parts[0])                       # ./check.sh: the file runs itself
    else:
        module = False
        while rest and rest[0].startswith("-"):
            flag = rest.pop(0)
            if flag == "-c" and rest:
                code.append(rest.pop(0))
                break
            if flag == "-m" and rest:
                rest.pop(0)
                module = True
                break
        else:
            if rest:
                runs.append(rest.pop(0))
        if module:                                  # python -m pytest <tests>: all run
            runs += [part for part in rest if not part.startswith("-")]
            rest = []
    args = [part.split("=", 1)[-1] for part in rest if part.split("=", 1)[-1]]
    runs += [str(rel) for rel in (invocation.get("files") or {}) if str(rel) not in runs]
    return list(dict.fromkeys(runs)), args, code


#: The sha256 of no bytes: an empty file is a copy of nothing.
_EMPTY = _sha(b"")


def given_reproduction(invocations: list[dict[str, Any]], *, copies: Path,
                       snapshot: dict[str, str], run_dir: Path,
                       claim: str = "",
                       file_inputs: frozenset[str] = frozenset()) -> list[str]:
    """What shows the claim's reproduction was GIVEN to the mode, or []: exactly the files
    the platform copied in as the brief's claim input (`input_guard.copy`), which it knows.

    ``copies`` are the run's copies of the input and ``snapshot`` their files' hashes
    before the mode ran (`input_guard.snapshot_copies`); ``invocations`` the before-runs
    `outcomes` kept; ``claim`` the knob that carries the claim (`claim_knob`). GIVEN only
    when a file is, or is inside, the claim input's copy (``knob-<claim>/``), or IS a
    declared file input itself (a knob in ``file_inputs`` that points to a single file); a
    file that is merely inside a directory input that is not the claim input (e.g. a project
    runner in ``target``) is not given. When ``claim`` is empty, all copies are considered
    (legacy).

    GIVEN when a before-run ran a file, or was handed a script, test or
    patch file (`_is_repro_file`), that is one of the files in the input copies (or the
    run's own copies of its inputs, `run_inputs.FOLDER`) where the platform put it, or
    holds the same bytes as one (also a file since removed, by the text
    `outcomes.run_script` kept of it); or its inline code is such a file's text. A file
    the mode adds to its copies is not one of them (writing there is its own finding).
    Anything else counts as the mode's own (its agent's or its code's), whoever wrote
    it."""
    from refactory_dsh import run_inputs

    run_dir = Path(run_dir).resolve()
    if claim:
        def _is_given_entry(key: str) -> bool:
            if key.startswith(f"knob-{claim}/"):
                return True
            if not key.startswith("knob-"):
                return False
            knob_name = key.split("/", 1)[0].removeprefix("knob-")
            return knob_name in file_inputs
        snapshot = {k: v for k, v in snapshot.items() if _is_given_entry(k)}
    # Each folder of copies, and how its paths are named in ``snapshot``.
    roots = [(Path(copies).resolve() if Path(copies).exists() else Path(copies).absolute(), ""),
             (run_dir / run_inputs.FOLDER, "knob-")]
    inputs = {entry.split("@", 1)[0].split(":", 1)[0]: rel for rel, entry in snapshot.items()
              if not rel.endswith(".git")}
    inputs.pop(_EMPTY, None)

    def resolved(path: Path) -> Path:
        try:
            return path.resolve()
        except (OSError, RuntimeError):
            return path.absolute()

    def copied(path: Path) -> bool:
        """Whether ``path`` is one of the files the platform copied in, where it put it."""
        where = resolved(path)
        return any(where.is_relative_to(root)
                   and prefix + where.relative_to(root).as_posix() in snapshot
                   for root, prefix in roots)

    def copy_of(data: bytes | str | None) -> str:
        """The input file ``data`` is a byte-for-byte copy of, or ''. A file is read as
        bytes (a CRLF copy is a copy); kept or inline text is encoded as it was kept."""
        if data is None:
            return ""
        return inputs.get(_sha(data if isinstance(data, bytes) else data.encode()), "")

    given: list[str] = []
    for invocation in invocations:
        cwd = Path(str(invocation.get("cwd") or ""))
        kept = {str(rel): str(text) for rel, text in (invocation.get("files") or {}).items()
                if isinstance(text, str)}
        runs, args, code = _ran(invocation)
        for text in code:
            if copy_of(text):
                given.append(f"its inline check is the input's {copy_of(text)}")
        for name, ran in [*((name, True) for name in runs), *((name, False) for name in args)]:
            # A test named by its pytest node id (``repro/r1.py::test_a``) is its file.
            name = name.split("::", 1)[0]
            path = Path(name) if Path(name).is_absolute() else cwd / name
            if not ran and not (_is_repro_file(path) or Path(name).suffix in REPRO_SUFFIXES):
                continue
            how = "ran" if ran else "was given"
            if copied(path):
                given.append(f"the check {how} {name}, a file the platform copied in as an input")
                continue
            try:
                data: bytes | str | None = path.read_bytes() if path.is_file() else None
            except OSError:
                data = None
            if data is None:
                data = kept.get(name, kept.get(Path(name).as_posix()))
            if copy_of(data):
                given.append(f"the check {how} {name}, a copy of the input's {copy_of(data)}")
    return list(dict.fromkeys(given))


def _confirm(ctx: Any, before: outcomes.ClaimRun, afters: list[Path],
             knob: str, *, smoke_workdir: Path | None = None,
             smoke_elapsed_s: float | None = None,
             smoke_timeout_s: float | None = None) -> tuple[str, list[str]]:
    """Run the kept checks again and compare: a mismatch is a finding; a check that cannot
    be run again (not a test or a script, or its folder gone) is advice.

    The before-run's cwd and command arguments may point to a worktree that the agent
    patched after recording the claim. The re-run redirects them to the immutable input
    copy (``smoke_workdir/input-copies/knob-…``) or the claim-time snapshot
    (``smoke_workdir/claim-baseline``), so it reproduces the state the claim was made on."""
    if not before.deterministic or not before.invocation:
        return "", [f"the before-run of the claim in `{knob}` names no check to run again "
                    "(it is not from claim_from_tests or claim_from_script): confirm it ran"]
    invocation = dict(before.invocation)
    if smoke_workdir is not None:
        invocation = _redirect_to_immutable(invocation, smoke_workdir, knob)
    scratch = ctx.workdir / "claim-rerun"
    # The package as the check built it (`package_check.view_root`), with its declaration.
    tools = any((ctx.workdir / "accept").glob(f"*/.factory/packages/{ctx.facts.get('name')}/tools.py"))
    again = _rerun(invocation, scratch / "before", tools=tools,
                   smoke_elapsed_s=smoke_elapsed_s, smoke_timeout_s=smoke_timeout_s)
    if again is None:
        return "", [f"the before-run's check of the claim in `{knob}` could not be run again "
                    "(its folder is gone): confirm it ran"]
    if bool(again.get("holds")) != before.holds or again.get("crashed"):
        return (f"the before-run the mode kept says the claim in `{knob}` held, but its check "
                f"run again on the original says it does not ({again.get('detail')}): keep "
                "the check's real outcome"), []
    advice = []
    for path in afters:
        after = outcomes.read_claim(path.parent.parent, outcomes.AFTER)
        if after is None or not after.deterministic or not after.invocation:
            continue
        again = _rerun(after.invocation, scratch / "after", tools=tools,
                       smoke_elapsed_s=smoke_elapsed_s, smoke_timeout_s=smoke_timeout_s)
        if again is None:
            advice.append("the after-run's check could not be run again (its folder is "
                          "gone): confirm the result was checked")
        elif bool(again.get("holds")) != after.holds:
            return (f"the after-run the mode kept says the claim held: {after.holds}, but "
                    f"its check run again says {bool(again.get('holds'))}"), []
    return "", advice


def _smoke_runs_code(ctx: Any) -> bool:
    """Whether the smoke on the brief's sample kept a claim check that is a test or a
    script: the mode's reproduction is code."""
    smoke = ctx.read_json("smoke.json", {}) or {}
    if not smoke.get("workdir"):
        return False
    workdir = Path(str(smoke["workdir"]))
    for stage in (outcomes.BEFORE, outcomes.AFTER):
        for path in _kept(workdir, f"claim-{stage}.json"):
            run = outcomes.read_claim(path.parent.parent, stage)
            if run is not None and run.deterministic:
                return True
    return False


def _placebos(befores: list[Path]) -> list[str]:
    """The probe's before-runs whose check said the claim holds having run nothing
    (`ran_nothing`): what the tool's own check found is kept as ``found``."""
    import json

    found = []
    for path in befores:
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        run = outcomes.read_claim(path.parent.parent, outcomes.BEFORE)
        if isinstance(data, dict) and data.get("found") is True and run and ran_nothing(run):
            found.append(path.name)
    return found


def _node_at(workdir: Path, path: Path) -> str:
    """The node that was running when ``path`` was written, from the run's ``graph_state``
    events (both runtimes write them), or ''."""
    import json
    from datetime import datetime

    try:
        written = path.stat().st_mtime
        lines = (workdir / ".refactory" / "events.jsonl").read_text().splitlines()
    except OSError:
        return ""
    node = ""
    for line in lines:
        try:
            event = json.loads(line)
            if event.get("kind") != "graph_state" or event.get("status") != "executing":
                continue
            at = datetime.fromisoformat(str(event["at"]).replace("Z", "+00:00")).timestamp()
        except (ValueError, KeyError, TypeError, AttributeError):
            continue
        if at > written:
            break
        running = [entry.get("id") if isinstance(entry, dict) else entry
                   for entry in event.get("running_nodes") or ()]
        node = ", ".join(str(entry) for entry in running if entry) or node
    return node


def _completed(workdir: Path) -> list[str]:
    import json

    try:
        status = json.loads((workdir / ".refactory" / "spine-status.json").read_text())
    except (OSError, ValueError):
        return []
    return [str(node) for node in (status.get("completed") or ()) if node] \
        if isinstance(status, dict) else []


def _ignored_probe(workdir: Path, befores: list[Path]) -> str:
    """Plain words for a mode that went on past the probe's before-check: what the
    platform did, where the mode went on, and what to write instead."""
    fix = ("act on the return: `before = outcomes.record_claim(...); if not before.holds: "
           "return outcomes.not_reproducible(ctx.workdir, before)`")
    nodes = _completed(workdir)
    order = f"; its nodes ran in this order: {', '.join(nodes)}" if nodes else ""
    folder = f" (the probe's run folder: {workdir.resolve()})"
    if not befores:
        return (f"it kept no before-check in the probe run, so it never saw the platform's "
                f"forced result: record one with `outcomes.record_claim(..., outcomes.BEFORE, "
                f"...)` and {fix}{order}{folder}")
    node = _node_at(workdir, befores[0])
    where = f" in node `{node}`" if node else ""
    return (f"the platform forced `outcomes.record_claim(..., outcomes.BEFORE, ...)` to "
            f"return holds=False (`{outcomes.PROBE_ENV}`), and the mode went on{where} as if "
            f"the claim held: {fix}. This is the package check's claim probe, not the run on "
            f"its own result{order}{folder}")


def run_satisfied(ctx: Any, *, project: Path | None = None, guard: Path | None = None,
                  identifier: str, check_input: bool = True,
                  agent_nodes: list[str] | None = None,
                  smoke_done: Any = None) -> dict[str, Any]:
    """The platform's "claim already satisfied" case: the mode once more on the brief's
    samples, copied, with the before-check told the claim no longer holds
    (`outcomes.PROBE_ENV`). It must report not reproducible, keep no after-run and write
    nothing into its copies; with its reproduction GIVEN (`given_reproduction`), it must
    call no model. A before-check that said "holds" having run nothing, in a mode whose
    reproduction is code, is a placebo (`_placebos`; the smoke beside it, ``smoke_done``,
    is waited for to tell). Writes `RECEIPT`; raises `Finding`, or
    `input_guard.InputChanged` for a write into the person's input."""
    from refactory_dsh import create_ops, input_guard, registry, sandbox
    from refactory_dsh.paths import project_for_nodes

    knob = claim_knob(ctx)
    if not knob or not identifier:
        return {}
    name = str(ctx.facts["name"])
    person = project_for_nodes()
    view = Path(project) if project is not None else None
    brief = ctx.read_json("brief.json", {}) or {}
    declared = tuple(brief.get("requires_input") or ())
    samples = create_ops._smoke_samples(ctx)
    context = create_ops._model_context(ctx)
    timeout_s = int(ctx.knob("smoke_timeout_s", sandbox.DEFAULT_MODEL_SMOKE_TIMEOUT_S))
    budget = getattr(ctx, "budget", None)
    if budget is not None:
        budget.checkpoint()
        context["budget_ledger"] = str(budget.path)
    split, _record = create_ops._smoke_split(ctx)
    agents = list(agent_nodes if agent_nodes is not None else
                  create_ops._agent_nodes(name) if view is None else
                  create_ops._agent_nodes(name, view))
    model = bool(agents)
    inputs = input_guard.resolve(identifier, person, None, samples=samples, declared=declared,
                                 run_root=ctx.workdir)
    if guard is None:
        input_guard.baseline(ctx.workdir, inputs)
    else:
        input_guard.window_baseline(ctx.workdir, guard, inputs)
    workdir = ctx.workdir / "smoke-claim" / uuid.uuid4().hex
    copies = workdir / "input-copies"
    key = new_key()
    overrides, _sources = input_guard.copy(inputs, copies, run_dir=workdir)
    before = input_guard.snapshot_copies(copies)
    result = sandbox.smoke(identifier, workdir, project=view or person, model=model,
                           knobs={**samples, **overrides}, model_context=context,
                           timeout_s=timeout_s, smoke_items=1,
                           env={outcomes.PROBE_ENV: outcomes.PROBE_SATISFIED,
                                outcomes.KEY_ENV: key},
                           **split)
    written = input_guard.copy_changes(before, input_guard.snapshot_copies(copies))
    # Confinement (`run_confine`) re-copies inputs into the run; a write there is the
    # same offence (`run_inputs.copy_changes` checks those copies against the same
    # baseline).
    from refactory_dsh import run_inputs
    written = written or run_inputs.copy_changes(workdir, before)
    if check_input:
        input_guard.check(ctx.workdir, at=guard)
    verdict_files = _kept(workdir, outcomes.VERDICT_FILE)
    verdicts = [_verdict(path) for path in verdict_files]
    afters = _kept(workdir, f"claim-{outcomes.AFTER}.json")
    befores = _kept(workdir, f"claim-{outcomes.BEFORE}.json")
    runs = [run for run in (outcomes.read_claim(path.parent.parent, outcomes.BEFORE)
                            for path in befores) if run is not None]
    file_knobs = frozenset(inp.name for inp in inputs
                           if inp.kind == "knob" and inp.path.is_file())
    given = given_reproduction(
        [run.invocation for run in runs if run.deterministic and run.invocation],
        copies=copies, snapshot=before, run_dir=workdir, claim=knob,
        file_inputs=file_knobs)
    calls = result.payload.get("model_calls")
    problems: list[str] = []
    by_hand = _hand_written([*befores, *afters, *verdict_files], key)
    if by_hand:
        problems.append(f"{', '.join(sorted(set(by_hand)))} were not written by `outcomes`")
    if not result.ok or result.payload.get("exit_ok") is False:
        problems.append("the run did not end ok: "
                        + (result.problem() if not result.ok else
                           str(result.payload.get("error") or "")))
    if outcomes.NOT_REPRODUCIBLE not in verdicts:
        problems.append(f"it did not report {outcomes.NOT_REPRODUCIBLE!r} "
                        f"(`outcomes.not_reproducible`); it reported {verdicts or 'no verdict'}"
                        + ("; " + _ignored_probe(workdir, befores) if not afters else ""))
    if afters:
        problems.append("it went on to change the input and kept an after-run")
    if written:
        problems.append("it wrote into its copy of the input: " + "; ".join(written[:3]))
    # A reproduction the mode was GIVEN (a file the platform copied in as an input) runs,
    # and stops the tool, before any agent. Any other check may follow an agent (one may
    # write it), and a claim only a model can judge (a feature request) may cost a call.
    if calls and given:
        problems.append(f"it made {calls} model call(s) before stopping, but its reproduction "
                        f"was given ({'; '.join(given)}), so it must run, and stop the tool, "
                        "before any agent")
    placebos = _placebos(befores)
    if placebos and smoke_done is not None:
        # The smoke runs beside this run (`package_check._run_stages`): its kept checks
        # say whether the mode's reproduction is code, so wait for it.
        cancel = sandbox.CANCEL.get(None)
        while not smoke_done.wait(1.0):
            if cancel is not None and cancel.is_set():
                break
    if placebos and _smoke_runs_code(ctx):
        problems.append("its before-check said the claim holds having run nothing (no test, "
                        "no script, no output): a placebo. Check the claim with the "
                        "reproduction itself, or record BEFORE on the agent's first version")
    reason = ("given a claim that already holds no longer (the platform's case: the "
              "before-check finds it satisfied), the mode must stop with the honest result "
              "and change nothing, but " + "; ".join(problems)) if problems else ""
    review_marker = ctx.read_json(REVIEW_MARKER, {}) or {}
    receipt = {"mode": identifier, "claim": knob, "workdir": str(workdir.resolve()),
               "verdicts": verdicts, "model_calls": calls, "written": written,
               "reproduction": {"given": given},
               "status": "finding" if problems else "pass",
               **({"reason": reason} if reason else {}),
               **({"review": True} if review_marker.get("review") else {})}
    ctx.write_json(RECEIPT, receipt)
    if problems:
        checked = registry.workspace_root(view or person) / name
        if (checked / registry.ORIGIN).is_file():
            registry.record_smoke(checked, registry.SMOKE_PENDING)
        raise Finding(receipt)
    return receipt
