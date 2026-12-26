"""The success author (C55 v1, advisory): cases of the brief's success condition, written
by an agent the builder never meets.

**Who and when.** `start` runs at the design's approval (the ``start_success_author`` op
between ``gate_strategy`` and the build loop) and starts the author detached, so it works
beside the first build instead of before it (`main`). It works in a folder outside the run
directory (`root`, under `platform_cases.cases_root`), on copies of the brief's sample, and
reads only the brief and the success check (`success_check.read`): never the
package, the diff or the builder's answer. Its model calls are the run's, on its budget.

**What it writes.** One folder per case under ``cases/``, each in the probe-file form
(`probe_rerun`): ``case.json``, the case's ``input/`` (the sample, changed), and an
``oracle.py`` that judges a *subject* given as ``CASE_SUBJECT`` and exits 0 (holds) or 1
(does not hold): an assertion, never a crash. ``case.json``::

    {"id": "relative-import", "output": "changes_code", "family": "other_form",
     "brief_quote": "<the words of the brief the case tests>",
     "form": "<what differs from the sample, in words>",
     "knobs": {"repo": "input/repo"},
     "subject": "patched_input" | "result",
     "validate": [{"subject": "input/repo", "expect": "fail"},
                  {"subject": "refs/expected", "expect": "pass"}],
     "differ": ["refs/fix_a", "refs/fix_b"]}

Per output kind (`success_check.CONTRACTS`): a code change's oracle is a hidden test of
the condition, failing on the input and passing on the author's reference fix; a test or
check output's oracle runs what was produced against two independently written correct
fixes (which must differ, ``differ``) and a plausibly wrong one; produced files are
resolved or parsed by a method of the oracle's own; a report's input is synthetic with a
known answer. An output of a kind with no contract gets no case of its own. ``other_form`` cases give the sample in another form the brief's words cover.

**Checked before use** (`validate`, code): every ``validate`` subject gets the outcome it
expects, the cases' references that must differ do, and the oracle tells at least one
pass from one fail. A case that fails this is given back to the author once with what
failed (`repair`, as C50's probe gate gives a broken probe one repair); still broken, it
is ``oracle-invalid`` and never a finding.

**Advisory.** The package check beside the reviews runs the valid cases on the attempt
(`run_cases`), once the author is done, and records them (`RECEIPT`): a case the tool
fails is a warning for the person, never a send-back, until the cases are measured on
packages outside the benchmark. A case found once is retired: shown to the builder in
full (`RETIRED`), and the author writes a second instance of its family in another form
(`request_instance`).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

#: The receipt the package check writes in the run directory (property-level only).
RECEIPT = "authored-cases.json"
#: Where a retired case is shown to the builder in full, in the run directory.
RETIRED = "authored-cases"
#: Why a retired case was retired, in its folder there: ``failed`` or ``leaked``.
RETIRED_WHY = "retired.json"
#: The author's status, in its root.
STATUS = "status.json"
#: The agent's node id, for its route and its receipts.
NODE = "success_author"
#: Overrides the command `start` runs (a test's stand-in author).
COMMAND_ENV = "REFACTORY_SUCCESS_AUTHOR_COMMAND"

FAMILIES = ("other_form", "contract", "expected_answer")
SUBJECTS = ("patched_input", "result")
EXPECT = ("pass", "fail")


class ExpectedAnswerFinding(Exception):
    """The tool's result differs from the person's expected answers beside the sample."""

    def __init__(self, reason: str):
        super().__init__(reason)

#: How long one oracle run may go without output.
ORACLE_INACTIVITY_S = 120


def root(workdir: Path) -> Path:
    """The author's folder for the run at ``workdir``: outside the run directory."""
    from refactory_dsh.platform_cases import cases_root

    return cases_root(workdir) / "authored"


def status(folder: Path) -> dict[str, Any]:
    try:
        return json.loads((Path(folder) / STATUS).read_text())
    except (OSError, ValueError):
        return {}


def _write_status(folder: Path, **fields: Any) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    current = status(folder)
    (folder / STATUS).write_text(json.dumps({**current, **fields}, indent=2) + "\n")


def _alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
    except (OSError, TypeError, ValueError):
        return False
    return True


# ── the prompt ────────────────────────────────────────────────────────────────────────

PROMPT = (
    "You write test cases for a tool someone else is building. You never see the tool. "
    "Your cases check the brief's success condition independently of it.\n\n"
    "Brief: {brief}\n\n"
    "## The success check the person approved\n{success_check}\n\n"
    "## The sample\nCopies of the brief's sample inputs are in `sample/<knob>/` here, by "
    "the knob that takes them: {samples}.\n\n"
    "## What to write\n"
    "Write each case as a folder `cases/<id>/` holding `case.json`, `input/<knob>/` (a "
    "copy of the sample, changed as the case needs) and `oracle.py`. The oracle judges a "
    "subject whose path is in the environment variable `CASE_SUBJECT` and exits 0 when the "
    "brief's condition holds for it and 1 when it does not, by an assertion: it must never "
    "crash. It decides by a method of its own, never by the words a tool prints.\n"
    "`case.json`: {{\"id\", \"output\": one of the outputs above, \"family\": "
    "\"other_form\" | \"contract\", \"brief_quote\": the brief's words the case tests, "
    "\"form\": what differs from the sample, in words, \"knobs\": {{<knob>: \"input/<knob>\"}}, "
    "\"subject\": \"patched_input\" (the case's input with the tool's patch applied) or "
    "\"result\" (the tool's run folder, holding what it wrote), \"validate\": [{{\"subject\": <a path in the "
    "case>, \"expect\": \"pass\" | \"fail\"}}], \"differ\": [<paths that must differ>]}}.\n"
    "For each output with a contract, at least one `contract` case:\n{contracts}\n"
    "And one or two `other_form` cases: the sample in another form the brief's words "
    "cover (another syntax, layout or wording of the same thing), whose oracle checks the "
    "condition on it.\n"
    "Every case's `validate` must show its oracle telling a right subject from a wrong "
    "one: at least one `pass` and one `fail`, with the reference subjects you wrote "
    "under `refs/`. References that must be independent (two correct fixes) must really "
    "differ in how they fix it, not only in names; list them in `differ`.\n"
    "{extra}"
    "Write nothing outside this folder. Stop when the cases are written.\n"
)

CONTRACT_LINES = {
    "changes_code": "- changes_code: a hidden test of the condition as `oracle.py`, failing on "
                    "the input and passing on your reference fix (`refs/fixed/<knob>`); "
                    "subject `patched_input`.",
    "writes_test": "- writes_test: two independently written correct fixes (`refs/fix_a`, "
                   "`refs/fix_b`, different in method, not only in names) and one plausibly "
                   "wrong fix (`refs/wrong`); the oracle applies the tool's produced tests "
                   "(found in the subject) to each and passes only when they fail on the input, "
                   "pass on both correct fixes and fail on the wrong one; subject "
                   "`patched_input`; list both fixes in `differ`.",
    "writes_check": "- writes_check: as for a test: two independently written correct fixes "
                    "and one plausibly wrong one, which the produced check must tell apart.",
    "writes_files": "- writes_files: the oracle resolves or parses the produced files by its "
                    "own method (a runtime signal, an AST walk), never a text search; it fails "
                    "on the untransformed input and passes on your hand-made expected result "
                    "(`refs/expected/<knob>`).",
    "writes_report": "- writes_report: a synthetic input whose answer you know; the oracle "
                     "compares the report's verdict in the subject (`result`) with that "
                     "answer; validate it on a reference report with the right answer and one "
                     "with the wrong one.",
}


def prompt(request: dict[str, Any]) -> str:
    """The author's prompt for ``request`` (`start` writes it)."""
    outputs = request.get("outputs") or []
    contracts = "\n".join(CONTRACT_LINES[kind] for kind in dict.fromkeys(
        output["kind"] for output in outputs) if kind in CONTRACT_LINES) or "- (none)"
    expected = request.get("expected_answers") or {}
    expected_note = ""
    if expected:
        names = ", ".join(f"`expected_answers/{name}`" for name in sorted(expected))
        expected_note = (
            f"The brief's expected answers are in {names} (read-only). Write one "
            "case that runs the tool on the unchanged sample and compares "
            "its result with those answers, using a comparer of your own (never the tool's "
            "`score()`), and the brief's tolerance where it gives one. The oracle must print "
            "each differing row (missed, extra or wrong) in plain words before exiting 1.\n"
        )
    return PROMPT.format(brief=request.get("brief", ""),
                         success_check=request.get("card", ""),
                         samples=", ".join(f"`{knob}`" for knob in request.get("samples") or {})
                         or "(none)",
                         contracts=contracts,
                         extra=request.get("extra", "") + expected_note)


# ── expected answers beside the sample ────────────────────────────────────────────────


def _copy_expected_answers(copied: dict[str, str], brief_text: str,
                           workspace: Path,
                           all_sample_paths: list[Path] | None = None,
                           sample_texts: list[str] | None = None) -> dict[str, str]:
    """Copy siblings of each sample value that the brief mentions into the author's
    workspace as read-only expected answers.  Returns ``{name: source}`` for each copied
    sibling, empty when none qualify.  Decides from the brief's own words, not from
    file-name lists: a sibling whose name the brief text names whole (outside the sample
    paths the brief gives) is copied.  A sibling that is or contains any sample input is
    never an expected answer."""
    from refactory_dsh.create_ops import _blank_named, _named_in

    resolved = list(all_sample_paths or [])
    filtered_brief = brief_text
    for text in (sample_texts or []):
        filtered_brief = _blank_named(text, filtered_brief)
    expected: dict[str, str] = {}
    for _knob, source_path in copied.items():
        parent = Path(source_path).parent
        if not parent.is_dir():
            continue
        sample_name = Path(source_path).name
        for sibling in sorted(parent.iterdir()):
            if sibling.name == sample_name or sibling.name.startswith(".") \
                    or sibling.name == "__pycache__":
                continue
            if any(sp == sibling or sp.is_relative_to(sibling) for sp in resolved):
                continue
            if not _named_in(sibling.name, filtered_brief):
                continue
            dest = workspace / "expected_answers" / sibling.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if sibling.is_dir():
                shutil.copytree(sibling, dest, symlinks=True,
                                ignore=shutil.ignore_patterns(".git", "__pycache__"))
            else:
                shutil.copy2(sibling, dest)
            os.chmod(dest, 0o444 if dest.is_file() else 0o555)
            expected[sibling.name] = str(sibling)
    return expected


def _trees_match(a: Path, b: Path) -> bool:
    a_files = sorted(p.relative_to(a) for p in a.rglob("*") if p.is_file()
                     and "__pycache__" not in p.parts)
    b_files = sorted(p.relative_to(b) for p in b.rglob("*") if p.is_file()
                     and "__pycache__" not in p.parts)
    if a_files != b_files:
        return False
    return all((a / rel).read_bytes() == (b / rel).read_bytes() for rel in a_files)


def _is_expected_answer_case(case_path: Path, workspace: Path) -> bool:
    if not (workspace / "expected_answers").is_dir():
        return False
    try:
        spec = json.loads((case_path / "case.json").read_text())
    except (OSError, ValueError):
        return False
    knobs = spec.get("knobs") or {}
    if not knobs:
        return False
    for knob, relative in knobs.items():
        case_input = case_path / str(relative)
        sample_input = workspace / "sample" / knob
        if not case_input.is_dir() or not sample_input.is_dir():
            return False
        if not _trees_match(case_input, sample_input):
            return False
    oracle = case_path / "oracle.py"
    if not oracle.is_file():
        return False
    source = oracle.read_text(errors="replace") + json.dumps(spec)
    if "expected_answers" not in source:
        return False
    return True


# ── starting it ───────────────────────────────────────────────────────────────────────


def start(ctx: Any) -> dict[str, Any]:
    """Start the author for this run, detached, unless it runs or ran already. An op, at
    the design's approval: it returns at once."""
    from refactory_dsh import create_ops, success_check
    from refactory_dsh.paths import project_for_nodes
    from refactory_dsh.platform_cases import enabled

    if not enabled(ctx) or not _authoring(ctx):
        return {"success_author": "off"}
    import hashlib

    folder = root(ctx.workdir)
    current = status(folder)
    # Every reader of the success condition reads it through `success_check.read`; the
    # brief's fields are brought in line first (C57's verifier reads them).
    check = success_check.adopt(ctx.workdir)
    if not check.contracted:
        return {"success_author": "none: " + success_check.card(check)}
    # The author writes from the condition as the person approved it, corrections
    # included: one that changed since it started starts it again.
    said = hashlib.sha256(success_check.card(check).encode()).hexdigest()[:16]
    if current.get("card") == said and (current.get("state") == "done" or (
            current.get("state") == "running" and _alive(current.get("pid")))):
        return {"success_author": current.get("state")}
    brief = ctx.read_json("brief.json", {}) or {}
    samples = create_ops._smoke_samples(ctx)
    project = Path(project_for_nodes())
    workspace = folder / "workspace"
    if workspace.exists():
        from refactory_dsh.platform_cases import force_remove
        force_remove(workspace)
    (workspace / "cases").mkdir(parents=True)
    copied = {}
    all_resolved: list[Path] = []
    sample_texts: list[str] = []
    for knob, value in samples.items():
        source = Path(str(value)).expanduser()
        source = source if source.is_absolute() else project / source
        if str(value).strip():
            all_resolved.append(source)
            sample_texts.append(str(value))
        if str(value).strip() and source.is_dir():
            shutil.copytree(source, workspace / "sample" / knob, symlinks=True,
                            ignore=shutil.ignore_patterns(".git", ".factory", "__pycache__"))
            copied[knob] = str(source)
    expected_answers = _copy_expected_answers(
        copied, str(brief.get("brief") or ctx.facts.get("brief") or ""), workspace,
        all_sample_paths=all_resolved, sample_texts=sample_texts)
    context = create_ops._model_context(ctx)
    budget = getattr(ctx, "budget", None)
    if budget is not None:
        context["budget_ledger"] = str(budget.path)
    request = {"brief": str(brief.get("brief") or ctx.facts.get("brief") or ""),
               "card": success_check.card(check),
               "outputs": [{"kind": o.kind, "what": o.what} for o in check.outputs],
               "samples": copied, "context": context, "workspace": str(workspace),
               "card_hash": said, "expected_answers": expected_answers}
    (folder / "manifest.json").unlink(missing_ok=True)
    shutil.rmtree(folder / "results", ignore_errors=True)
    _write_status(folder, state="starting", card=said, pid=None)
    (folder / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    command = (os.environ.get(COMMAND_ENV, "").split() or [sys.executable, "-m",
                                                            "refactory_dsh.success_author"])
    log = (folder / "author.log").open("ab")
    process = subprocess.Popen([*command, str(folder)], stdin=subprocess.DEVNULL, stdout=log,
                               stderr=subprocess.STDOUT, start_new_session=True,
                               cwd=str(folder))
    _write_status(folder, state="running", pid=process.pid, started=time.time(), error="",
                  card=said)
    return {"success_author": "started"}


def _authoring(ctx: Any) -> bool:
    """Whether the run's knob asks for authored cases (on by default with the platform's)."""
    value = ctx.knob("success_author", True)
    return value not in (False, "false", "False", "off", "0", 0)


def main(argv: list[str] | None = None) -> int:
    """The detached author: one session in its workspace, then the code's validation, one
    repair of what failed it, and ``done``."""
    folder = Path((argv if argv is not None else sys.argv[1:])[0]).resolve()
    request: dict[str, Any] = {}
    try:
        request = json.loads((folder / "request.json").read_text())
        author(folder, request)
    except BaseException as exc:  # noqa: BLE001 - recorded for the package check
        if _current(folder, request):
            _write_status(folder, state="failed", error=f"{type(exc).__name__}: {exc}",
                          ended=time.time())
        return 1
    if _current(folder, request):
        _write_status(folder, state="done", ended=time.time())
    return 0


def _current(folder: Path, request: dict[str, Any]) -> bool:
    """Whether ``request`` is still the author's: a start for a changed condition makes
    an older author's results stale, and they are not written."""
    return status(folder).get("card") == request.get("card_hash")


def _client(request: dict[str, Any]) -> Any:
    from refactory_dsh.model import DshModelClient

    return DshModelClient(**request.get("context") or {}).for_node(NODE)


def author(folder: Path, request: dict[str, Any], *, client: Any = None) -> list[dict[str, Any]]:
    """Ask for the cases, validate them, give the invalid ones one repair, validate again;
    writes ``manifest.json`` and returns it."""
    client = client or _client(request)
    workspace = Path(request["workspace"])
    client.complete(prompt(request), workdir=folder, cwd=workspace, confine=True)
    manifest = validate_all(workspace)
    broken = [case for case in manifest if case["status"] == "oracle-invalid"]
    if broken:
        extra = ("## Repair\nThese cases failed the platform's check of their oracle; fix "
                 "each (its oracle, its references or its `validate`), or delete its folder:\n"
                 + "\n".join(f"- `cases/{case['id']}`: {case['reason']}" for case in broken)
                 + "\n")
        client.complete(prompt({**request, "extra": extra}), workdir=folder, cwd=workspace,
                        confine=True)
        manifest = validate_all(workspace)
    if not _current(folder, request):
        return manifest
    retired = {entry["id"] for entry in _manifest(folder) if entry.get("retired")}
    manifest = [{**entry, **({"retired": True} if entry["id"] in retired else {})}
                for entry in manifest]
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


# ── validation, by code ───────────────────────────────────────────────────────────────


def run_oracle(case: Path, subject: Path) -> tuple[str, str]:
    """``(result, detail)``: ``pass`` (exit 0), ``fail`` (an exit on purpose) or ``crash``
    (`outcomes.run_script`'s crash: an uncaught exception, a missing interpreter)."""
    from refactory_dsh.outcomes import run_script

    outcome = run_script([sys.executable, "oracle.py"], cwd=case,
                         env={"CASE_SUBJECT": str(Path(subject).resolve()),
                              "PYTHONDONTWRITEBYTECODE": "1"},
                         inactivity_s=ORACLE_INACTIVITY_S)
    if outcome.crashed:
        return "crash", outcome.summary
    tail = "\n".join(outcome.stdout.strip().splitlines()[-5:])
    detail = tail or outcome.summary
    return ("pass" if outcome.returncode == 0 else "fail"), detail


def _tree(path: Path) -> dict[str, list[str]]:
    path = Path(path)
    if path.is_file():
        return {path.name: [line.rstrip() for line in path.read_text(errors="replace").splitlines()
                            if line.strip()]}
    return {p.relative_to(path).as_posix(): [line.rstrip() for line in
                                             p.read_text(errors="replace").splitlines()
                                             if line.strip()]
            for p in sorted(path.rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


def validate(case: Path) -> tuple[bool, str]:
    """Whether the case's oracle may be trusted, and why not."""
    try:
        spec = json.loads((case / "case.json").read_text())
    except (OSError, ValueError) as exc:
        return False, f"case.json cannot be read: {exc}"
    problems = []
    if not (case / "oracle.py").is_file():
        problems.append("no oracle.py")
    if spec.get("family") not in FAMILIES:
        problems.append(f"family {spec.get('family')!r} is not one of {', '.join(FAMILIES)}")
    if spec.get("subject") not in SUBJECTS:
        problems.append(f"subject {spec.get('subject')!r} is not one of {', '.join(SUBJECTS)}")
    if not str(spec.get("brief_quote") or "").strip():
        problems.append("no brief_quote")
    knobs = spec.get("knobs")
    if not isinstance(knobs, dict) or not knobs or not all(
            (case / str(value)).exists() for value in knobs.values()):
        problems.append("knobs must name the case's inputs, each a path in the case")
    checks = spec.get("validate") if isinstance(spec.get("validate"), list) else []
    if {c.get("expect") for c in checks if isinstance(c, dict)} != set(EXPECT):
        problems.append("validate must hold at least one pass and one fail")
    if problems:
        return False, "; ".join(problems)
    for check in checks:
        subject = case / str(check.get("subject") or "")
        if not subject.exists():
            return False, f"validate names {check.get('subject')!r}, which is not in the case"
        got, detail = run_oracle(case, subject)
        if got != check.get("expect"):
            return False, (f"the oracle gave {got} on {check.get('subject')}, which expects "
                           f"{check.get('expect')}: {detail}")
    differ = [case / str(path) for path in spec.get("differ") or []]
    if any(not path.exists() for path in differ):
        return False, "differ names a path that is not in the case"
    trees = [_tree(path) for path in differ]
    for index, first in enumerate(trees):
        for second in trees[index + 1:]:
            if first == second:
                return False, "two references that must differ are the same"
    return True, ""


def validate_all(workspace: Path) -> list[dict[str, Any]]:
    """Every case folder of the workspace, with its status: ``valid`` or ``oracle-invalid``."""
    manifest = []
    for case in sorted(p for p in (Path(workspace) / "cases").iterdir() if p.is_dir()) \
            if (Path(workspace) / "cases").is_dir() else []:
        ok, reason = validate(case)
        try:
            spec = json.loads((case / "case.json").read_text())
        except (OSError, ValueError):
            spec = {}
        manifest.append({"id": case.name, "path": str(case), "output": spec.get("output", ""),
                         "family": spec.get("family", ""), "form": spec.get("form", ""),
                         "brief_quote": spec.get("brief_quote", ""),
                         "status": "valid" if ok else "oracle-invalid", "reason": reason})
    return manifest


# ── running the cases on an attempt (advisory) ────────────────────────────────────────


def _manifest(folder: Path) -> list[dict[str, Any]]:
    try:
        loaded = json.loads((folder / "manifest.json").read_text())
    except (OSError, ValueError):
        return []
    return loaded if isinstance(loaded, list) else []


def _subject(case: Path, spec: dict[str, Any], workdir: Path, scratch: Path) -> Path | None:
    """What the oracle judges: the case's input with the tool's change applied, or the
    tool's run folder (what it wrote). None when the change does not apply."""
    from refactory_dsh import platform_cases
    from refactory_dsh.platform_cases import force_remove

    if spec.get("subject") == "result":
        return Path(workdir)
    knob, relative = next(iter(dict(spec.get("knobs") or {}).items()))
    target = scratch / knob
    if target.exists():
        force_remove(target)
    shutil.copytree(case / str(relative), target, symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    patch = platform_cases.find_patch(Path(workdir))
    if patch is not None and patch.read_text(errors="replace").strip():
        try:
            platform_cases.apply(patch, target)
        except ValueError:
            return None
    return target


def verdict(*, ok: bool, timed_out: bool, error: str, returncode: int | None,
            oracle: str, detail: str) -> tuple[str, str]:
    """``(status, reason)`` for one authored case: ``pass``, ``finding`` or ``inconclusive``."""
    from refactory_dsh import platform_cases

    unjudged = platform_cases._unjudged(ok=ok, timed_out=timed_out, error=error,
                                        returncode=returncode)
    if unjudged[0]:
        return unjudged
    if not ok:
        return "finding", f"the tool stopped with an error on a case the brief covers: {error}"
    if oracle == "pass":
        return "pass", "the condition holds on the tool's result"
    if oracle == "fail":
        return "finding", f"the condition does not hold on the tool's result: {detail}"
    return "inconclusive", f"the case's oracle could not judge the result: {detail}"


def run_cases(ctx: Any, *, project: Path | None, guard: Path, identifier: str,
              described: Any, agent_nodes: list[str] | None) -> dict[str, Any]:
    """Run the author's valid cases on the attempt, once its manifest is ready, and record
    them (`RECEIPT`), advisory: a case the tool fails is a warning and is retired (shown
    to the builder in full, `RETIRED`, and a second instance in another form is asked
    for, `request_instance`). Results are kept per commit, so a commit is judged once."""
    import uuid

    from refactory_dsh import create_ops, sandbox, target_guard
    from refactory_dsh.platform_cases import force_remove

    folder = root(ctx.workdir)
    state = status(folder)
    if not state:
        return {}
    commit = str(ctx.facts.get("commit") or "")
    cache = folder / "results" / f"{commit or 'none'}.json"
    if commit and cache.is_file():
        receipt = json.loads(cache.read_text())
        ctx.write_json(RECEIPT, receipt)
        return receipt
    if state.get("state") != "done":
        receipt = {"status": state.get("state") or "unknown",
                   "reason": state.get("error") or "the author has not finished; its cases "
                             "run on a later check", "cases": []}
        ctx.write_json(RECEIPT, receipt)
        return receipt
    manifest = _manifest(folder)
    ready = [entry for entry in manifest if entry.get("status") == "valid"
             and not entry.get("retired")]
    rows = [_row(entry) for entry in manifest if entry.get("status") == "oracle-invalid"]
    # The leak canary: a case whose own text the package's code holds word for word (and
    # the brief, the design and the sample do not) has reached the builder; it is retired
    # unjudged and a new instance is asked for.
    leaked = [entry for entry in ready if _leaked(ctx, project, folder, entry)]
    for entry in leaked:
        rows.append({**_row(entry), "status": "leaked",
                     "reason": "the package's code holds this case's own text word for word"})
        _retire(ctx, entry, "leaked")
        target_guard.warn(f"the package's code holds the text of the sealed case "
                          f"{entry['id']} word for word; it is retired and a new one asked for")
    ready = [entry for entry in ready if entry not in leaked]
    if ready:
        cases = []
        for entry in ready:
            spec = json.loads((Path(entry["path"]) / "case.json").read_text())
            cases.append({"name": entry["id"], "family": "authored", "expect": "no_success",
                          "knobs": {knob: str((Path(entry["path"]) / str(value)).resolve())
                                    for knob, value in dict(spec["knobs"]).items()},
                          "spec": spec, "path": entry["path"]})
        scratch = folder / "subjects" / uuid.uuid4().hex
        ran = create_ops.run_adversarial(
            ctx, project=project, guard=guard / "authored", identifier=identifier,
            described=described, check_input=False, agent_nodes=agent_nodes, cases=cases,
            output_root=folder / "runs" / (commit or "none"), receipt_name=RECEIPT,
            timeout_s=int(ctx.knob("smoke_timeout_s", sandbox.DEFAULT_MODEL_SMOKE_TIMEOUT_S)))
        found = []
        for plan, entry, outcome in zip(ran["planned"], ran["results"], ran["outcomes"]):
            case, result = plan["case"], outcome["result"]
            workdir = Path(entry["workdir"])
            ok, error, _score = create_ops.case_outcome(result, workdir)
            oracle, detail = "", ""
            if ok:
                subject = _subject(Path(case["path"]), case["spec"], workdir,
                                   scratch / case["name"])
                oracle, detail = (run_oracle(Path(case["path"]), subject) if subject is not None
                                  else ("crash", "the tool's run left nothing to judge"))
            status_, reason = verdict(ok=ok, timed_out=result.timed_out, error=error,
                                      returncode=result.returncode, oracle=oracle, detail=detail)
            listed = next(e for e in manifest if e["id"] == case["name"])
            rows.append({**_row(listed), "status": status_, "reason": reason})
            if status_ == "finding":
                found.append(listed)
        for entry in found:
            _retire(ctx, entry, "failed")
            target_guard.warn(f"the tool failed the authored case {entry['id']} "
                              f"({entry.get('family')}, {entry.get('form')}); see {RETIRED}/"
                              f"{entry['id']} in the run directory")
        leaked += found
    if leaked:
        (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        request_instance(folder, leaked)
    workspace = folder / "workspace"
    expected_findings = []
    if (workspace / "expected_answers").is_dir():
        for row in rows:
            if row.get("status") != "finding":
                continue
            entry = next((e for e in manifest if e["id"] == row["id"]), None)
            if entry and _is_expected_answer_case(Path(entry["path"]), workspace):
                expected_findings.append(row)
    statuses = {row["status"] for row in rows}
    receipt = {"status": ("finding" if "finding" in statuses else "none" if not rows else
                          "pass" if statuses == {"pass"} else "partial"),
               "advisory": not expected_findings, "cases": rows}
    ctx.write_json(RECEIPT, receipt)
    if commit:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(receipt, indent=2) + "\n")
    # Recorded: the attempt's runs and subjects go (the cases and their results stay).
    force_remove(folder / "runs" / (commit or "none"))
    force_remove(folder / "subjects")
    if expected_findings:
        raise ExpectedAnswerFinding(expected_findings[0]["reason"])
    return receipt


def _leaked(ctx: Any, project: Path | None, folder: Path, entry: dict[str, Any]) -> bool:
    from refactory_dsh import adversarial, registry
    from refactory_dsh.paths import project_for_nodes

    package = registry.workspace_root(Path(project or project_for_nodes())) / str(ctx.facts["name"])
    if not package.is_dir():
        return False
    allowed = "\n".join([json.dumps(ctx.read_json("brief.json", {}) or {}),
                         ctx.read_text("design.md") if ctx.exists("design.md") else "",
                         adversarial._texts([folder / "workspace" / "sample"])])
    return bool(adversarial.literal_matches(package, cases=[Path(entry["path"]) / "input"],
                                            allowed=allowed))


def _row(entry: dict[str, Any]) -> dict[str, Any]:
    """A case as the run directory may show it before it is retired: its property, never
    its instance."""
    return {key: entry.get(key, "") for key in ("id", "output", "family", "form", "brief_quote",
                                                 "status", "reason")}


def _retire(ctx: Any, entry: dict[str, Any], why: str) -> None:
    """Show the case to the builder in full, in the run directory: found once, it is
    spent as a sealed case. ``why`` -- the tool ``failed`` it, or it ``leaked`` and was
    never judged -- is kept beside it (`RETIRED_WHY`) for the run's report."""
    target = Path(ctx.workdir) / RETIRED / entry["id"]
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(entry["path"], target, symlinks=True,
                    ignore=shutil.ignore_patterns("__pycache__"))
    (target / RETIRED_WHY).write_text(json.dumps({"why": why}) + "\n")
    entry["retired"] = True


def request_instance(folder: Path, found: list[dict[str, Any]]) -> None:
    """Ask the author, detached, for one second instance of each found case's family, in
    another form, not only other names. Asked once per case."""
    fresh = [entry for entry in found if not str(entry["id"]).endswith("-b")]
    if not fresh:
        return
    request = json.loads((folder / "request.json").read_text())
    request["extra"] = (
        "## A second instance\nEach of these cases was found and is now shown to the "
        "builder. Write one new case for each, `cases/<id>-b/`: the same output and family, "
        "the same brief words, but another form of the input (another syntax, layout or "
        "wording), not the same one with new names:\n"
        + "\n".join(f"- `{e['id']}` ({e.get('output')}, {e.get('family')}): {e.get('form')}"
                     for e in fresh) + "\n")
    (folder / "request.json").write_text(json.dumps(request, indent=2) + "\n")
    command = (os.environ.get(COMMAND_ENV, "").split() or [sys.executable, "-m",
                                                            "refactory_dsh.success_author"])
    log = (folder / "author.log").open("ab")
    process = subprocess.Popen([*command, str(folder)], stdin=subprocess.DEVNULL, stdout=log,
                               stderr=subprocess.STDOUT, start_new_session=True,
                               cwd=str(folder))
    _write_status(folder, state="running", pid=process.pid, started=time.time(), error="")


if __name__ == "__main__":  # pragma: no cover - the detached author's entry point
    raise SystemExit(main())
