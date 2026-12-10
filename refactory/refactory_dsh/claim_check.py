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
  reproduction was GIVEN (`given_reproduction`: a reproducer or fix patch among the
  inputs, or a before-run of a file that was in them), it must also call no model, so
  it runs before any paid agent call (`run_satisfied`). A test or script only the
  mode's agent wrote cannot run before that agent, so its calls are allowed; the
  honest result is still required. "Only the agent wrote" is shown by the agent
  worker's copy of its delivery, kept outside the run, and counts only when the mode's
  own code ran behind the shield (`ops_shield`); otherwise main's rule holds. A before-check that said "holds" without running
  anything (a placebo) is a finding. Only agent nodes' calls are counted: a call an
  op makes to a model API itself is not seen.
- **The checks are the tool's own.** Under the package check, `outcomes` signs the claim
  files (`outcomes.KEY_ENV`): one written by hand is refused. A deterministic before-run
  (and after-run, while its folder is there) is run again and must agree; one that
  cannot be run again is advice for the reviewers (`hygiene.advise`), not a refusal.

Both are typed findings (`Finding`), repaired by the builder like the empty-input run's.
A tool with no ``claim`` is not asked.
"""
from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

from refactory_dsh import outcomes

#: The receipt of the "claim already satisfied" run.
RECEIPT = "claim-check.json"


class Finding(ValueError):
    """The mode's claim evidence is missing or wrong: a repairable code finding, typed."""

    def __init__(self, receipt: dict[str, Any]):
        self.receipt = receipt
        super().__init__(f"claim evidence check: {receipt.get('reason')}")


class MirrorUnrecorded(RuntimeError):
    """The probe's agents finished behind a confirmed shield, but the platform kept no
    record of what they delivered (`agent_delivery.MIRROR_ENV`): a platform failure,
    never the mode's (`package_check._is_platform_error` stops the run on it)."""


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
    if old_cwd and "/.refactory/worktrees/" in old_cwd and isinstance(cmd, list):
        invocation["cmd"] = [arg.replace(old_cwd, new_cwd) if old_cwd in arg else arg
                             for arg in cmd]
    return invocation


def _rerun(invocation: dict[str, Any], workdir: Path) -> dict[str, Any] | None:
    """The kept check run again, in a sandbox as the smoke ran it (`outcomes.rerun`)."""
    import json
    import os

    from refactory_dsh import sandbox

    code = ("import json\nfrom refactory_dsh import outcomes\n"
            f"run = outcomes.rerun({invocation!r}, inactivity_s=120)\n"
            "print(json.dumps(run.to_json() if run else None))\n")
    workdir.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    inv_cwd = str(invocation.get("cwd") or "")
    if inv_cwd:
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{inv_cwd}:{existing}" if existing else inv_cwd
    result = sandbox.run_sandboxed(code, workdir=workdir, env=env, timeout_s=300)
    try:
        return json.loads((result.stdout or "").strip().splitlines()[-1])
    except (ValueError, IndexError):
        return None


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
                                        smoke_workdir=workdir)
    receipt = {"claim": knob, "before": [str(path) for path in befores],
               "status": "finding" if reason else "pass", "advice": advice,
               **({"reason": reason} if reason else {})}
    if reason:
        raise Finding(receipt)
    from refactory_dsh import hygiene
    hygiene.advise(ctx, advice)
    return advice


def ran_nothing(run: outcomes.ClaimRun) -> bool:
    """A check of the claim that names nothing it ran and keeps nothing it saw: not a
    test or a script (no invocation), and no output."""
    return not run.deterministic and not run.invocation and not run.output.strip()


#: The files a reproduction is run from, or is: a script, a test, a fix patch.
REPRO_SUFFIXES = (".py", ".sh", ".bash", ".patch", ".diff")
#: Folder or file name parts that mark a file inside an input as a reproduction.
_REPRO_WORDS = ("test", "repro", "check")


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


def _looks_like_repro(rel: str) -> bool:
    """A path inside an input named like a reproduction (``tests/``, ``repro/``,
    ``check_x.py``), or a shell script or patch."""
    parts = Path(rel).parts
    return Path(rel).suffix in (".sh", ".bash", ".patch", ".diff") or any(
        word in part.lower() for part in parts for word in _REPRO_WORDS)


#: Programs that run a file named after them (``python check.py``): the file is what runs.
_INTERPRETER = __import__("re").compile(
    r"^(python[\d.]*|pypy[\d.]*|bash|sh|zsh|dash|node|perl|ruby|Rscript|julia)$")
#: Input files read for their normal forms (`input_forms`), at most.
_FORM_FILE_MAX, _FORM_FILES_MAX = 256 * 1024, 5000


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


def _forms(text: str) -> set[str]:
    """The normal forms a copy with small edits still shares with its original: the
    text without blank lines, ``#`` comment lines and spacing, and for Python, its syntax
    tree without comments, docstrings and with every name renamed in order of first use."""
    import ast
    import re

    forms: set[str] = set()
    plain = re.sub(r"\s+", " ", " ".join(
        line.strip() for line in text.splitlines()
        if line.strip() and not line.strip().startswith("#"))).strip()
    if len(plain) >= 16:
        forms.add("t:" + _sha(plain.encode()))
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        return forms
    names: dict[str, str] = {}

    def canonical(name: str) -> str:
        return names.setdefault(name, f"v{len(names)}")

    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if isinstance(body, list):
            node.body = [stmt for stmt in body if not (
                isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str))] or [ast.Pass()]
        if isinstance(node, ast.Name):
            node.id = canonical(node.id)
        elif isinstance(node, ast.arg):
            node.arg = canonical(node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            node.name = canonical(node.name)
        elif isinstance(node, ast.alias) and node.asname:
            node.asname = canonical(node.asname)
    dumped = ast.dump(tree, annotate_fields=False, include_attributes=False)
    if len(tree.body) and len(dumped) >= 64:
        forms.add("p:" + _sha(dumped.encode()))
    return forms


def input_forms(copies: Path) -> dict[str, Any]:
    """Before the mode runs: the normal forms (`_forms`) of the text files in its copies
    of the input, and the paths there named like a reproduction (`_looks_like_repro`),
    inside each input (``knob-<k>/`` left off)."""
    forms: set[str] = set()
    named: set[str] = set()
    count = 0
    copies = Path(copies)
    for path in sorted(copies.rglob("*")) if copies.is_dir() else ():
        rel = path.relative_to(copies)
        if ".git" in rel.parts or not path.is_file() or count >= _FORM_FILES_MAX:
            continue
        inner = Path(*rel.parts[1:]).as_posix() if len(rel.parts) > 1 else rel.as_posix()
        if _looks_like_repro(inner) or path.suffix in REPRO_SUFFIXES and len(rel.parts) > 2:
            named.add(inner)
        try:
            if path.stat().st_size > _FORM_FILE_MAX:
                continue
            forms |= _forms(path.read_text(encoding="utf-8"))
            count += 1
        except (OSError, UnicodeDecodeError):
            continue
    return {"forms": forms, "named": sorted(named)}


#: The fewest characters (whitespace collapsed) a delivered file must hold to show that a
#: check the mode ran is its agent's: a line or two is anyone's.
DELIVERED_MIN = 40


def _normal(text: str) -> str:
    """``text`` with every run of whitespace one space, trimmed: how files are compared."""
    import re

    return re.sub(r"\s+", " ", text).strip()


def _whole_files(text: str) -> list[str]:
    """Each whole file a delivered ``text`` holds: the text itself, each ``===FILE:``
    block's body (`repo_change.BLOCK`), and each file a unified diff adds whole."""
    from refactory_dsh.repo_change import BLOCK

    files = [text]
    heads = list(BLOCK.finditer(text))
    for index, head in enumerate(heads):
        if head.group(1) == "FILE":
            end = heads[index + 1].start() if index + 1 < len(heads) else len(text)
            files.append(text[head.end():end])
    lines = text.splitlines()
    at = 0
    while at < len(lines):
        if lines[at].startswith("--- /dev/null") and at + 1 < len(lines) \
                and lines[at + 1].startswith("+++ "):
            added: list[str] = []
            at += 2
            while at < len(lines) and not lines[at].startswith(("diff ", "--- ")):
                if lines[at].startswith("+"):
                    added.append(lines[at][1:])
                at += 1
            files.append("\n".join(added))
        else:
            at += 1
    return files


def delivered_texts(mirror: Path | None, agent_nodes: list[str] | None) -> list[str]:
    """Each whole file the mode's agents delivered in the probe, as their workers kept it
    OUTSIDE the run (``mirror``, `agent_delivery.MIRROR_ENV`), whitespace collapsed
    (`_normal`): each delivered file, each final response, and each file either of them
    holds whole (`_whole_files`). Nothing in the run folder counts: a mode's own code can
    write there."""
    import json

    nodes = set(agent_nodes or ())
    texts: list[str] = []
    if not nodes or mirror is None or not Path(mirror).is_dir():
        return texts
    for receipt in sorted(Path(mirror).glob("*/receipt.json")):
        try:
            record = json.loads(receipt.read_text())
        except (OSError, ValueError):
            continue
        if (not isinstance(record, dict) or record.get("node") not in nodes
                or record.get("status") != "delivered"):
            continue
        kept = [receipt.parent / "final-response.txt",
                *(receipt.parent / str(rel) for rel in (record.get("files") or {}).values())]
        for path in kept:
            try:
                if path.is_file() and path.resolve().is_relative_to(receipt.parent.resolve()):
                    texts += [_normal(whole) for whole in _whole_files(path.read_text(errors="replace"))]
            except OSError:
                continue
    return list(dict.fromkeys(text for text in texts if text))


#: Folders `_copy_in_run` never looks in, and the most folders it walks.
_COPY_SKIP = frozenset({".git", "node_modules", "__pycache__", ".venv"})
_COPY_DIRS_MAX = 20000


def _copy_in_run(run_dir: Path, copies_root: Path, rel: str, body: str) -> Path | None:
    """A file in the run ``run_dir``, outside its input copies (``copies_root``), whose
    path ends in ``rel`` and whose text is ``body`` (whitespace collapsed), or None.

    Where a check that ran in a folder since removed still is: a throwaway copy is made
    from a folder of the run (its worktree), which keeps the file."""
    import re

    parts = Path(rel).parts
    if not parts or ".." in parts:
        return None
    walked = 0
    for dirpath, dirnames, filenames in os.walk(run_dir):
        walked += 1
        if walked > _COPY_DIRS_MAX:
            return None
        here = Path(dirpath)
        dirnames[:] = [name for name in dirnames if name not in _COPY_SKIP
                       and (here / name).resolve() != copies_root]
        if parts[-1] not in filenames:
            continue
        candidate = here / parts[-1]
        if candidate.relative_to(run_dir).parts[-len(parts):] != parts or candidate.is_symlink():
            continue
        try:
            if re.sub(r"\s+", " ", candidate.read_text(encoding="utf-8")).strip() == body:
                return candidate
        except (OSError, UnicodeDecodeError):
            continue
    return None


def mirrored_nodes(mirror: Path | None, agent_nodes: list[str] | None) -> list[str]:
    """The agent nodes whose workers kept a delivery, of any status, in ``mirror``."""
    import json

    nodes = set(agent_nodes or ())
    found: list[str] = []
    if not nodes or mirror is None or not Path(mirror).is_dir():
        return found
    for receipt in sorted(Path(mirror).glob("*/receipt.json")):
        try:
            record = json.loads(receipt.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(record, dict) and record.get("node") in nodes:
            found.append(str(record["node"]))
    return sorted(set(found))


def begun_deliveries(mirror: Path | None, agent_nodes: list[str] | None) -> int:
    """How many deliveries the agent nodes' workers began in the probe, as they kept it in
    ``mirror`` (`agent_delivery.mirror_begun`): each is a model call at least. Outside
    the run, so a mode's code cannot hide one, as it could delete the run's own worker
    receipts that the reported count is read from (`dsh_runtime.spine_model_calls`)."""
    import json

    from refactory_dsh.agent_delivery import MIRROR_BEGUN

    nodes = set(agent_nodes or ())
    if not nodes or mirror is None or not Path(mirror).is_dir():
        return 0
    count = 0
    for begun in Path(mirror).glob(f"*/{MIRROR_BEGUN}"):
        try:
            record = json.loads(begun.read_text())
        except (OSError, ValueError):
            continue
        count += isinstance(record, dict) and record.get("node") in nodes
    return count


def given_reproduction(invocations: list[dict[str, Any]], *, values: dict[str, Any],
                       copies: Path, snapshot: dict[str, str], project: Path,
                       run_dir: Path, inputs: dict[str, Any] | None = None,
                       delivered: list[str] | None = None) -> tuple[list[str], list[str]]:
    """Whether the claim's reproduction was GIVEN to the mode, or its agent wrote it:
    ``(given, own)``, each a list of what shows it.

    Read only from what the platform holds, never from what the mode declares:
    ``values`` are the knob values the platform ran the mode with (the brief's samples,
    the person's ``--sample`` values, the mode's defaults); ``copies``, ``snapshot`` and
    ``inputs`` (`input_forms`) the run's copies of the input as they were before the mode
    ran; ``delivered`` what its agents delivered (`delivered_texts`); ``invocations`` the
    before-runs `outcomes` kept. GIVEN, any of:

    - a knob value names a script, test or patch file (`REPRO_SUFFIXES`, or ``#!``):
      outside the run, or inside one of the input copies under a reproduction's name
      (`_looks_like_repro`), whichever knob carries it, declared or not;
    - the check ran a file, whatever its suffix, that is in an input copy or in an input
      the knobs name, or one at an input file's path; or a script, test or patch file at
      such a path among its arguments;
    - a file it ran, or its inline code, is a copy of an input file with small edits
      (`_forms`: comments, spacing, names) or names an input file named like a
      reproduction.

    ``own``: the files the check ran that exist in this run, outside the input copies,
    none of the above, and that are, whole, a file one of the mode's agents delivered
    (`delivered_texts`, at least `DELIVERED_MIN` characters). A file whose folder the
    mode removed after the check (a throwaway copy) counts by the text
    `outcomes.run_script` kept of it, only where the run still holds a file of that path
    and text (`_copy_in_run`). Anything else (a file that does not exist, one the mode's own code
    wrote) shows nothing, so a test or script with no ``own`` file is not shown to be the
    agent's."""
    import re

    run_dir = Path(run_dir).resolve()
    copies = Path(copies)
    copies_root = copies.resolve() if copies.exists() else copies.absolute()
    given: list[str] = []
    forms = set((inputs or {}).get("forms") or ())
    named = list((inputs or {}).get("named") or ())
    inside = [rel for rel in snapshot if not rel.endswith(".git")]
    # Whole delivered files (`delivered_texts`): a check is the agent's only when it is
    # one of them, never a piece of one.
    delivered_files = {_normal(text) for text in delivered or ()}

    def resolved(path: Path) -> Path:
        try:
            return path.resolve()
        except (OSError, RuntimeError):
            return path.absolute()

    def in_run(path: Path) -> bool:
        return resolved(path).is_relative_to(run_dir)

    originals: list[Path] = []
    for knob, value in sorted(values.items()):
        text = str(value or "").strip() if isinstance(value, str) else ""
        if not text or "\n" in text or len(text) > 4096:
            continue
        candidate = Path(text).expanduser()
        found = candidate if candidate.is_absolute() else Path(project) / candidate
        try:
            if found.exists() and not in_run(found):
                originals.append(resolved(found))
            if found.is_absolute() and _is_repro_file(found) and (
                    not in_run(found) or resolved(found).is_relative_to(copies_root)):
                given.append(f"the input `{knob}` is a reproduction file ({found.name})")
                continue
        except (OSError, ValueError):
            pass
        if not candidate.is_absolute():
            rel = candidate.as_posix()
            hit = next((key for key in inside if key.endswith("/" + rel)), "")
            if hit and _looks_like_repro(rel) and _is_repro_file(copies / hit):
                given.append(f"the knob `{knob}` names {rel}, a file in the input")

    def an_input(path: Path) -> bool:
        where = resolved(path)
        return where.is_relative_to(copies_root) or any(
            where == original or where.is_relative_to(original) for original in originals)

    def near_copy(text: str) -> bool:
        return bool(forms & _forms(text))

    def names_an_input(text: str) -> str:
        return next((rel for rel in named if rel in text), "")

    own: list[str] = []
    for invocation in invocations:
        cwd = Path(str(invocation.get("cwd") or ""))
        kept = {str(rel): str(text) for rel, text in (invocation.get("files") or {}).items()
                if isinstance(text, str)}
        runs, args, code = _ran(invocation)
        for text in code:
            rel = names_an_input(text)
            if rel:
                given.append(f"its inline check names {rel}, a file in the input")
            elif near_copy(text):
                given.append("its inline check is a copy of a file in the input")
        for name in args:
            path = Path(name) if Path(name).is_absolute() else cwd / name
            if not path.is_file():
                continue
            if an_input(path) and _is_repro_file(path):
                given.append(f"the check was given {name}, an input's file")
            elif (not Path(name).is_absolute() and _is_repro_file(path)
                  and any(key.endswith("/" + Path(name).as_posix()) for key in inside)):
                given.append(f"the check was given {name}, which is in the input")
        for name in runs:
            path = Path(name) if Path(name).is_absolute() else cwd / name
            exists = path.is_file()
            if an_input(path) and (exists or path.is_relative_to(copies)):
                given.append(f"the check ran {name}, which is an input's")
                continue
            if not Path(name).is_absolute() and any(
                    key.endswith("/" + Path(name).as_posix()) for key in inside):
                given.append(f"the check ran {name}, which is in the input")
                continue
            text = None
            recorded = kept.get(name, kept.get(Path(name).as_posix()))
            try:
                text = path.read_text(encoding="utf-8") if exists else recorded
            except (OSError, UnicodeDecodeError):
                text = recorded
            if text is not None and (near_copy(text) or _sha(text.encode()) in {
                    entry.split("@", 1)[0].split(":", 1)[0] for entry in snapshot.values()}):
                given.append(f"the check ran {name}, a copy of a file in the input")
                continue
            if text is not None and names_an_input(text):
                given.append(f"the check ran {name}, which names "
                             f"{names_an_input(text)}, a file in the input")
                continue
            body = re.sub(r"\s+", " ", text or "").strip()
            # A check that ran in a folder the mode has since removed (a throwaway copy, as
            # a brief can ask, d2_rc3_1210_0046) is the agent's only where the run still
            # holds the same file: at its path in a folder the copy was made from.
            there = exists or (not Path(name).is_absolute() and recorded is not None
                               and _copy_in_run(run_dir, copies_root, name, body) is not None)
            if (there and in_run(path) and len(body) >= DELIVERED_MIN
                    and body in delivered_files):
                own.append(name)
    if given:
        return list(dict.fromkeys(given)), []
    return [], list(dict.fromkeys(own))


def _confirm(ctx: Any, before: outcomes.ClaimRun, afters: list[Path],
             knob: str, *, smoke_workdir: Path | None = None) -> tuple[str, list[str]]:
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
    again = _rerun(invocation, scratch / "before")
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
        again = _rerun(after.invocation, scratch / "after")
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


#: The shields that keep a mode's code from the host's /tmp, where the probe's delivery
#: mirror is (`run_satisfied`): `run_shield.sh`'s kinds for package code.
CODE_SHIELDS = ("bwrap", "landlock", "landlock-restrict")


def ops_shield(workdir: Path) -> tuple[str, str]:
    """How the probe's run in ``workdir`` shielded the mode's own code (its ops, gates and
    data steps): ``(kind, "")``, or ``("", why it is not confirmed)``.

    Decided here, in the package check's own process, from the platform alone: this is
    Linux, nobody opted out (``REFACTORY_WORKSPACE_SANDBOX=unconfined``), and the
    platform's shield for a package's code (`run_confine.code_runner`, from the run's
    confinement record) puts one of `CODE_SHIELDS` in front of it. Without that shield
    (on a build that has none, too) a mode's code shares the host's /tmp and the agent
    workers' processes with the mirror, so nothing it shows can be the agent's."""
    import sys

    from refactory_dsh import run_confine
    from refactory_dsh.workspace import UNCONFINED_OPT_IN

    if not sys.platform.startswith("linux"):
        return "", f"there is no shield for a mode's code on {sys.platform}"
    if os.environ.get(UNCONFINED_OPT_IN[0], "") == UNCONFINED_OPT_IN[1]:
        return "", f"{UNCONFINED_OPT_IN[0]}={UNCONFINED_OPT_IN[1]} is set"
    code_runner = getattr(run_confine, "code_runner", None)
    if code_runner is None:
        return "", "this platform does not shield a mode's own code"
    try:
        found = code_runner(Path(workdir))
    except Exception as exc:  # ConfinementRefused, or a record it cannot read
        return "", f"its shield could not be confirmed: {exc}"
    runner = tuple(found[0]) if found else ()
    kind = (runner[runner.index("refactory-shield") + 1]
            if "refactory-shield" in runner[:-1] else "")
    if kind not in CODE_SHIELDS:
        return "", (f"its code ran behind {kind}, which leaves the host's /tmp reachable"
                    if kind else "the run's record names no shield for its code")
    return kind, ""


def run_satisfied(ctx: Any, *, project: Path | None = None, guard: Path | None = None,
                  identifier: str, check_input: bool = True,
                  agent_nodes: list[str] | None = None,
                  described: dict[str, Any] | None = None,
                  smoke_done: Any = None) -> dict[str, Any]:
    """The platform's "claim already satisfied" case: the mode once more on the brief's
    samples, copied, with the before-check told the claim no longer holds
    (`outcomes.PROBE_ENV`). It must report not reproducible, keep no after-run and write
    nothing into its copies; with its reproduction GIVEN (`given_reproduction`; the
    mode's defaults, ``described``, count as given too), or a test or script that names
    no file the agent wrote, it must call no model. A before-check that said "holds"
    having run nothing, in a mode whose reproduction is code, is a placebo (`_placebos`;
    the smoke beside it, ``smoke_done``, is waited for to tell). Writes `RECEIPT`; raises `Finding`, or `input_guard.InputChanged` for a write into the
    person's input, or `MirrorUnrecorded` (a platform error) when its agents finished
    behind the shield and the platform kept no record of what they delivered."""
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
    # What the mode's agents deliver is kept by their workers outside the run, where its
    # own code is not told to look (`agent_delivery.MIRROR_ENV`). Only in the host's /tmp:
    # never under the run folder, a memory folder, or a TMPDIR the shield lets a mode's
    # code write (`tempfile.gettempdir()` may be one of those here); behind the shield
    # (bwrap's own /tmp, Landlock's /tmp rule) its code cannot reach the host's /tmp.
    import shutil
    import tempfile

    from refactory_dsh import agent_delivery
    host_tmp = Path("/tmp")
    mirror = (Path(tempfile.mkdtemp(prefix="refactory-claim-", dir=host_tmp))
              if model and host_tmp.is_dir() else None)
    try:
        overrides, _sources = input_guard.copy(inputs, copies, run_dir=workdir)
        before = input_guard.snapshot_copies(copies)
        forms = input_forms(copies)
        result = sandbox.smoke(identifier, workdir, project=view or person, model=model,
                               knobs={**samples, **overrides}, model_context=context,
                               timeout_s=timeout_s, smoke_items=1,
                               env={outcomes.PROBE_ENV: outcomes.PROBE_SATISFIED,
                                    outcomes.KEY_ENV: key,
                                    **({agent_delivery.MIRROR_ENV: str(mirror)} if mirror
                                       else {})},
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
        deterministic = any(run.deterministic for run in runs)
        values = {**dict((described or {}).get("values") or {}), **samples}
        # A delivery is evidence only when the mode's own code could not have written it:
        # its code ran behind the shield (`ops_shield`), away from the host's /tmp.
        shield, unshielded = ops_shield(workdir) if model else ("", "")
        given, own = given_reproduction(
            [run.invocation for run in runs if run.deterministic and run.invocation],
            values=values, copies=copies, snapshot=before, project=view or person,
            run_dir=workdir, inputs=forms,
            delivered=delivered_texts(mirror, agents) if shield else [])
        mirrored = mirrored_nodes(mirror, agents)
        begun = begun_deliveries(mirror, agents)
    finally:
        if mirror is not None:
            shutil.rmtree(mirror, ignore_errors=True)
    calls = result.payload.get("model_calls")
    if begun and not (isinstance(calls, int) and calls >= begun):
        # The run's own count is read from its folder, which its code can change; the
        # deliveries its agents began, kept outside it, are calls all the same.
        calls = begun
    # Agents that finished behind the shield always leave their delivery in the mirror
    # (`agent_delivery.finish`). None there is the platform's failure: the mode is not
    # sent back for what the platform could not see, and nothing falls back to "given".
    # The run's own record of its steps says which agents finished (`_completed`).
    finished = [node for node in _completed(workdir) if node in agents]
    if calls and shield and finished and not mirrored:
        reason = (f"the platform could not record what the agent wrote: the probe's run of "
                  f"the mode made {calls} model call(s) behind the {shield} shield, and its "
                  f"agent step(s) {', '.join(finished)} finished, but the record of what "
                  "they delivered (the delivery mirror) holds nothing from any of them. This is a fault in re:factory, not in the "
                  "mode, so the mode is not sent back for it; the run stops here. The "
                  f"probe's run folder: {workdir.resolve()}")
        ctx.write_json(RECEIPT, {"mode": identifier, "claim": knob,
                                 "workdir": str(workdir.resolve()), "model_calls": calls,
                                 "code_shield": shield, "mirrored": [],
                                 "status": "platform_error", "reason": reason})
        raise MirrorUnrecorded(reason)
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
    # A reproduction the mode was GIVEN (a reproducer, a fix patch, a file of the input)
    # runs, and stops the tool, before any agent; so does a test or script that names no
    # file of the agent's. One only the agent wrote cannot run before it, and a claim only
    # a model can judge (a feature request) may cost a call.
    if calls and (given or (deterministic and not own)):
        why = ("; ".join(given) if given else
               "its reproduction is a test or a script that names no file its agent wrote")
        problems.append(f"it made {calls} model call(s) before stopping, but its reproduction "
                        f"was given ({why}), so it must run, and stop the tool, before any "
                        "agent" + (
                            f". The platform couldn't confirm the mode's code was shielded "
                            f"({unshielded}), so agent-written reproductions can't be told "
                            "apart from forged ones" if not given and unshielded else ""))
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
    receipt = {"mode": identifier, "claim": knob, "workdir": str(workdir.resolve()),
               "verdicts": verdicts, "model_calls": calls, "written": written,
               "reproduction": {"given": given, "agent_written": own},
               "code_shield": shield or None,
               **({"unshielded": unshielded} if unshielded else {}),
               "status": "finding" if problems else "pass",
               **({"reason": reason} if reason else {})}
    ctx.write_json(RECEIPT, receipt)
    if problems:
        checked = registry.workspace_root(view or person) / name
        if (checked / registry.ORIGIN).is_file():
            registry.record_smoke(checked, registry.SMOKE_PENDING)
        raise Finding(receipt)
    return receipt
