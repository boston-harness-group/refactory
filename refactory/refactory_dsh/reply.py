"""A person's plain words to a run: one reader, one way of acting on them.

Every place a person talks to a run comes here: the terminal at a gate (the spine asks
through the gate bridge, `steering.main`), ``refactory steer "<text>"`` (`console`), the
panel (the console's ``steer`` with ``text``) and the CEO's ``wf_steer`` with ``text``.
Design mode and create mode are read the same way: nothing here knows which mode a run
is.

**The judge reads, the code acts.** One model call with no tools (:func:`judge`) reads
the reply and answers with a structured reading (:class:`Reading`): the action, the
corrections word for word, its confidence and whether the reply pointed two ways. It
routes nothing. :func:`apply` turns a reading into the same ledger entries and controls
the flags write (``--verdict``, ``--note``, ``--resume``), and the graph routes on those
as it always has: a gate's edges on the verdict (`Ledger.take_verdict`), the build on the
corrections (`design_ops.gate_corrections_due`), a send-back's scope on
``classify_reloop``. So both runtimes take the same decision from the same entries.

**Corrections are the person's words.** A correction the judge gives that is not in the
reply, word for word, is not used: the whole reply is the correction instead
(:func:`_verbatim`). A paraphrase never becomes a requirement.

**When it asks first** (:meth:`Reading.needs_confirmation`): when the judge is less than
sure, when the reply points two ways, or when the action costs work (`COSTLY`). Otherwise
it acts and says what it understood in one line (:func:`echo`). An unconfirmed reading
waits in the run's reply log (`LOG`) until a "yes" (`confirm`) or a new reply replaces it.

Every reading and what became of it is appended to ``.refactory/replies.jsonl``: the
terminal prints each new echo from there, whichever entry point wrote it.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

#: What a reply can ask for.
ACTIONS: tuple[str, ...] = ("approve", "correct", "send_back", "stop", "resume", "question",
                            "deliver_draft", "delegate", "revoke")

#: The actions that cost work, which are always confirmed first.
COSTLY: frozenset[str] = frozenset({"stop", "send_back", "deliver_draft", "delegate"})

#: What the CEO may do where the person handed it the decision (`delegation`): answer the
#: question for them. Decisions between questions stay the person's.
DELEGABLE = frozenset({"approve", "send_back"})

#: How sure the judge is. Only ``high`` acts without asking.
CONFIDENCES: tuple[str, ...] = ("high", "medium", "low")

#: The run's reply log, one JSON object per line: each reading, and each change of its
#: status, the latest line for an id being its current state.
LOG = Path(".refactory") / "replies.jsonl"

#: The node id the judge's model call is made under (its worker receipt names it).
JUDGE_NODE = "read_reply"

#: Where the judge's call keeps its worker receipt, inside the run's own directory.
JUDGE_DIR = Path(".refactory") / "reply-judge"

#: The verdict an approval answers a gate with, and a send-back's.
APPROVE, SEND_BACK = "proceed", "reloop"

#: A bare reply that confirms, or declines, the reading waiting for a yes.
YES = frozenset({"y", "yes", "yeah", "yep", "ok", "okay", "sure", "do it", "go ahead", "confirm"})
NO = frozenset({"n", "no", "nope", "cancel", "don't", "dont", "do not"})

#: Statuses a reading moves through.
PENDING, APPLIED, DECLINED, REPLACED, REFUSED, EXPIRED = (
    "pending", "applied", "declined", "replaced", "refused", "expired")

#: Where a reply was said. A reply held for a yes is answered only in the channel it was
#: said in, by the person (`confirm`): never by the CEO.
CHANNELS: tuple[str, ...] = ("cli", "panel", "chat", "gate", "ceo")
CEO = "ceo"

#: What the CEO's own words may do: add a note, or ask a question for the person.
#: Everything else is the person's to decide.
CEO_ACTIONS = frozenset({"correct", "question"})

#: Words that make an approval or another decision conditional or doubtful: it is asked
#: about, never acted on (`_hedged`).
HEDGES = re.compile(
    r"\b(if|unless|as long as|provided|assuming|only when|once|not sure|unsure|maybe|perhaps|"
    r"not convinced|i guess|i suppose|doubt|worried|hmm)\b|\?", re.IGNORECASE)

#: Words a clause may start with before a correction that is still the whole clause.
LEADS = frozenset({"but", "and", "also", "so", "then", "please", "plus", "though", "however",
                   "just", "or", "too"})

#: The words a question starts with. A reply that starts with one, or ends in a question
#: mark, and says no approval or send-back (`APPROVES`, `SENDS_BACK`) is a question,
#: whatever the judge read (`_shape`): a question never decides anything.
QUESTION_WORDS = frozenset({"what", "why", "how", "can", "does", "will"})

#: Words that say an approval or a send-back outright.
APPROVES = re.compile(r"\b(approve[sd]?|approving|lgtm|looks good|sounds good|ship it|go ahead|proceed)\b",
                      re.IGNORECASE)
SENDS_BACK = re.compile(r"\b(send (it |this )?back|sent back|redo|re-do|reject(ed)?|start over|rework|"
                        r"reloop|scrap)\b", re.IGNORECASE)

#: An approval said first and outright: "approve", "ok, looks good", "yes, go ahead".
_APPROVAL_FIRST = re.compile(r"^(?:(?:ok|okay|yes|yep|sure|great|fine)[\s,!.]+)?"
                             r"(approve[sd]?|lgtm|looks good|sounds good|ship it|go ahead|proceed)\b",
                             re.IGNORECASE)
_NEGATION = re.compile(r"\b(not|don'?t|no|never|nothing|won'?t|can'?t|isn'?t)\b", re.IGNORECASE)


class ReplyError(ValueError):
    """A reply that cannot be read or acted on; nothing was applied."""


@dataclass
class Reading:
    """What the judge understood a reply to ask for, and where the run was."""

    text: str
    action: str
    corrections: list[str] = field(default_factory=list)
    question: str = ""
    confidence: str = "low"
    mixed: bool = False
    understood: str = ""
    source: str = "user-relayed"
    #: The `user` gate due when the reply was read, and the verdicts it takes; empty mid-run.
    gate: str = ""
    labels: list[str] = field(default_factory=list)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    status: str = PENDING
    echo: str = ""
    #: What applying it did: the verdict recorded, the notes, the control.
    applied: dict[str, Any] = field(default_factory=dict)
    #: Where it was said (`CHANNELS`), and the round of the run it was read in (`_round`):
    #: a reply held for a yes is answered only there, and only while the round stands.
    channel: str = "cli"
    round: str = ""
    #: Whether every correction is a whole clause of the reply (`_verbatim`); when one is
    #: not, the whole reply stands in for them and the reading is asked about.
    verbatim: bool = True
    #: For a ``delegate``: how far it reaches (`delegation.SCOPES`). For the CEO's act
    #: under a delegation: the delegation's id.
    scope: str = ""
    delegation: str = ""

    def needs_confirmation(self) -> bool:
        """Ask before acting: an unsure or mixed reading, one that costs work, or one
        whose corrections are not the person's own clauses."""
        if self.action == "question" and not self.mixed:
            return False  # it decides nothing and costs one bounded answer (`answer_question`)
        return (self.confidence != "high" or self.mixed or self.action in COSTLY
                or not self.verbatim)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Reading:
        known = {name for name in cls.__dataclass_fields__}
        return cls(**{key: value for key, value in data.items() if key in known})


# ── where the run is ───────────────────────────────────────────────────────


def situation(run_root: Path) -> dict[str, Any]:
    """Where the run stands for a reply: the `user` gate due (with its ask and verdicts),
    or none, and the run's status. Read from the run's own status and lowered graph
    (`console.gates`), which both runtimes write."""
    from refactory_dsh import console, run_state

    root = Path(run_root)
    gates = console.gates(root)
    gate = gates[0] if gates else {}
    prompt = str(gate.get("prompt") or "")
    # The ask is the prompt's last paragraph; the card before it is long and not needed.
    ask = prompt.strip().split("\n\n")[-1] if prompt.strip() else ""
    return {
        "gate": str(gate.get("id") or ""),
        "labels": [str(label) for label in gate.get("verdicts") or []],
        "ask": ask[:1500],
        "status": run_state.spine_status(root),
        "walked": run_state.walked(root),
    }


def _where(place: dict[str, Any]) -> str:
    if place.get("gate"):
        return (f"The run is waiting for the person at the question {place['gate']!r}: "
                f"{place.get('ask') or '(no question text)'}")
    status = place.get("status") or "unknown"
    return f"No question is waiting for the person; the run's status is {status!r}."


# ── the judge ──────────────────────────────────────────────────────────────

PROMPT = """You read one message a person sent to a running workflow, and say what they want done.
You do not answer them and you do not do anything yourself.

{where}

The message, exactly as they wrote it:
<<<
{text}
>>>

The actions:
- approve: they accept what the waiting question asks them to approve. Changes they ask for in
  the same message are its corrections.
- correct: they want something changed or added, without approving or rejecting anything.
- send_back: they reject the plan or design and want it redone.
- stop: they want the run paused now.
- resume: they want a paused run to carry on.
- question: they are asking something, not deciding anything.
- deliver_draft: they want what exists now delivered as it is ("give me what you have").
- delegate: they hand the decision to whoever drives the run ("you decide on this one", "use
  your judgement for the rest of this run"). Set delegate_scope: "visit" for this time the
  question is asked only, "gate" for this question every time it is asked (the default), or
  "run" for every question for the rest of the run.
- revoke: they take decisions back ("I'll decide again").

Fields:
- corrections: each change they ask for, copied word for word from the message: an exact
  substring, nothing added or reworded. Empty when they ask for no change.
- question: their question, word for word, when the action is question; otherwise "".
- confidence: "high" when the message clearly asks for one action; "medium" or "low" otherwise.
- mixed: true when the message points two ways (for example "looks good but redo the design").
  A conditional is not an approval: "I'd approve if it used Decimal" is mixed. Doubt makes it
  mixed too: "looks fine, but I'm not sure about the cache" is mixed.
- understood: one plain sentence saying what you understood.

Answer with exactly one JSON object and nothing else:
{{"action": "...", "corrections": [], "question": "", "confidence": "high", "mixed": false, "understood": "...", "delegate_scope": ""}}
"""


def prompt(text: str, place: dict[str, Any]) -> str:
    return PROMPT.format(where=_where(place), text=text)


def _norm(text: str) -> str:
    return " ".join(str(text).split()).lower().strip(" \"'“”‘’.")


_BOUNDARY = ".,;:!?()-\n"


def _whole_clause(span: str, reply: str) -> bool:
    """Whether ``span`` is a whole clause of ``reply``: it starts where a clause starts (the
    reply's start, punctuation, or a joining word such as "but" or "please") and ends where
    one ends. "do not use floats" holds no clause "use floats": the span would drop the
    "not" that starts its clause."""
    want = " ".join(span.split()).lower().strip(" \"'“”‘’.")
    whole = " ".join(reply.split()).lower()
    if not want:
        return False
    start = whole.find(want)
    while start >= 0:
        before = whole[:start].rstrip(" \"'“”‘’")
        after = whole[start + len(want):].lstrip(" \"'“”‘’")
        opens = not before or before[-1] in _BOUNDARY or before.split()[-1] in LEADS
        closes = not after or after[0] in _BOUNDARY or after.split()[0] in LEADS
        if opens and closes:
            return True
        start = whole.find(want, start + 1)
    return False


def _verbatim(corrections: list[str], text: str) -> tuple[list[str], bool]:
    """The corrections, each a whole clause of the person's reply, and True; else the whole
    reply as the one correction, and False, so the reading is asked about."""
    kept = [" ".join(str(c).split()).strip(" \"'“”‘’") for c in corrections if str(c).strip()]
    if not kept:
        return [], True
    if all(_whole_clause(c, text) for c in kept):
        return kept, True
    return [" ".join(text.split())], False


def _hedged(text: str) -> bool:
    """Whether a reply is conditional or doubtful ("if", "not sure", a question mark)."""
    return HEDGES.search(text) is not None


def _clauses(text: str) -> list[str]:
    """The reply cut where a clause ends (punctuation, or "but"), each with its own end mark."""
    parts = re.findall(r"[^,;.!?]+[,;.!?]*", " ".join(text.split()))
    out: list[str] = []
    for part in parts:
        out.extend(piece.strip() for piece in re.split(r"\bbut\b", part, flags=re.IGNORECASE) if piece.strip())
    return [part for part in out if part.strip(" ,;.!?")]


def _asks(text: str) -> bool:
    """Whether the reply is shaped as a question: it ends in "?" or starts with a question word."""
    body = " ".join(text.split()).strip(" \"'“”‘’")
    first = re.split(r"[\s,]+", body.lower(), maxsplit=1)[0] if body else ""
    return body.endswith("?") or first.strip("?") in QUESTION_WORDS


def _shape(text: str) -> str:
    """What a reply's own words say, before any judge: ``question`` (shaped as one, with no
    approval or send-back in it), ``approve_asking`` (an outright approval first, then a
    question: an approval with the question as its note), or ``""`` (the judge decides)."""
    body = " ".join(text.split())
    if SENDS_BACK.search(body):
        return ""
    if not APPROVES.search(body):
        return "question" if _asks(body) else ""
    first = _APPROVAL_FIRST.match(body)
    asked = _questions_in(body)
    if first is None or not asked or body[first.end():].lstrip().startswith("?"):
        return ""
    said = " ".join(clause for clause in _clauses(body) if not clause.endswith("?"))
    if HEDGES.search(body.replace("?", " ")) or _NEGATION.search(said):
        return ""
    return "approve_asking"


def _questions_in(text: str) -> str:
    """The question clauses of a reply that approves first, said together."""
    clauses = _clauses(text)
    return " ".join(clause for clause in clauses[1:] if clause.endswith("?"))


def parse(answer: str, text: str, place: dict[str, Any], *, source: str = "user-relayed") -> Reading:
    """The judge's answer as a :class:`Reading`, or :class:`ReplyError` when it is not one."""
    from refactory_dsh.agent_json import parse_agent_json

    try:
        data = parse_agent_json(answer, expect=("action",))
    except ValueError as exc:
        raise ReplyError(f"the reply could not be read: {exc}") from exc
    action = str(data.get("action") or "").strip().lower().replace("-", "_").replace(" ", "_")
    if action not in ACTIONS:
        raise ReplyError(f"the reply was read as {action!r}, which is not something a run can do")
    raw = data.get("corrections") or []
    raw = [str(c) for c in raw] if isinstance(raw, list) else [str(raw)]
    question = " ".join(str(data.get("question") or "").split())
    confidence = str(data.get("confidence") or "low").strip().lower()
    mixed = data.get("mixed") is True
    shape = _shape(text)
    doubtful = action in ("approve", "send_back") and HEDGES.search(text.replace("?", " ")) is not None
    if shape == "question" and action in ("approve", "send_back", "correct", "question") and not doubtful:
        # Shaped as a question, with no approval or send-back said: it is answered, never
        # taken as a decision or a change, whatever the judge read. A decision the judge
        # read with a doubt in it ("I guess it is fine?") is held for a yes instead.
        action, raw, confidence, mixed = "question", [], "high", False
        question = " ".join(text.split())  # the person's own words, never a paraphrase
    elif shape == "approve_asking" and action in ("approve", "correct", "question"):
        # "Approve, but why X?": the approval stands, and the question goes with it as its
        # note; it is not doubt, so it does not hold the approval for a yes.
        action, confidence, mixed = "approve", "high", False
        raw = [c for c in raw if not c.strip().endswith("?") and c.strip() not in _questions_in(text)]
        question = _questions_in(text)
    elif action != "question":
        question = ""
    corrections, verbatim = _verbatim(raw, text)
    if action in ("correct", "send_back") and not corrections:
        # What to change, or what was wrong, is the reply itself: asked about first.
        corrections, verbatim = [" ".join(text.split())], False
    # A decision said with a condition or a doubt is never taken as said.
    hedged = (action in ("approve", "send_back", "stop", "resume", "deliver_draft") and _hedged(text)
              and shape != "approve_asking")
    from refactory_dsh.delegation import SCOPES

    scope = str(data.get("delegate_scope") or "").strip().lower() if action == "delegate" else ""
    if action == "delegate" and scope not in SCOPES:
        scope = "gate"
    return Reading(
        text=text, action=action, corrections=corrections, verbatim=verbatim, scope=scope,
        question=question,
        confidence=confidence if confidence in CONFIDENCES else "low",
        mixed=mixed or hedged,
        understood=" ".join(str(data.get("understood") or "").split())[:300],
        source=source, gate=str(place.get("gate") or ""),
        labels=list(place.get("labels") or []),
    )


def _client(run_root: Path) -> Any:
    """The run's own model route, with no tools: the route its agents run on."""
    from refactory_dsh.model import DshModelClient

    try:
        config = json.loads((Path(run_root) / ".refactory/run-config.json").read_text())
    except (OSError, ValueError):
        config = {}
    context = config.get("model_context") if isinstance(config, dict) else None
    if isinstance(context, dict) and context:
        client = DshModelClient(**context)
    else:
        from refactory_dsh.interactive import require_route

        project = config.get("project") if isinstance(config, dict) else None
        client = DshModelClient(**require_route(DshModelClient(
            project=Path(project) if project else None).context()))
    return client.for_node(JUDGE_NODE, role="judge").with_tool_policy("none")


def judge(run_root: Path, text: str, place: dict[str, Any], *, source: str = "user-relayed",
          model: Any = None) -> Reading:
    """One model call reading ``text``; :class:`ReplyError` when it fails or is unreadable."""
    root = Path(run_root)
    work = root / JUDGE_DIR
    work.mkdir(parents=True, exist_ok=True)
    try:
        client = model if model is not None else _client(root)
        answer = client.complete(prompt(text, place), workdir=work, cwd=work)
    except ReplyError:
        raise
    except Exception as exc:  # noqa: BLE001 - any failure means nothing is applied
        raise ReplyError(f"the reply could not be read ({type(exc).__name__}: {exc})") from exc
    return parse(str(answer), text, place, source=source)


# ── answering a question at the gate ───────────────────────────────────────

#: The node id the answer's model call is made under, and where it keeps its receipt.
ANSWER_NODE = "answer_question"
ANSWER_DIR = Path(".refactory") / "gate-answers"

#: What the answer reads, as text in its prompt: the design, the brief and the review of
#: the strategy, each cut at `ANSWER_READ_CHARS`. The call has no tools to read more.
ANSWER_READS: tuple[str, ...] = ("design.md", "brief.json", "strategy-review.txt")
ANSWER_READ_CHARS = 40_000

#: One answer per question: at most this long to come, and this long when it does.
ANSWER_TIMEOUT_S = 120
ANSWER_CHARS = 1500

#: What an answer that names no section of the design, and does not say the design leaves
#: the question open, is followed by.
UNCITED = "(This answer names no section of design.md: check the design before relying on it.)"

ANSWER_PROMPT = """A person is deciding whether to approve a design before anything is built, and asked a
question first. Answer the question from the documents below, which are everything you know
about this run. You decide nothing: you do not approve, send back or recommend either.

- Cite the section of design.md your answer relies on by its heading, like (design.md, "Heading").
- When the documents do not answer the question, say so plainly, starting with
  "The design does not cover this.", then say in one sentence what it says nearest to it, if anything.
- At most 120 words of plain text: no JSON, no headings, no list of options.

The question they are deciding: {ask}

Their question, exactly as they wrote it:
<<<
{question}
>>>

{documents}
"""


def _answer_client(run_root: Path) -> Any:
    """The run's own model route for the answer: no tools, and a wall at `ANSWER_TIMEOUT_S`."""
    client = _client(run_root)
    client = client.for_node(ANSWER_NODE, role="judge").with_tool_policy("none")
    return client.with_wall(ANSWER_TIMEOUT_S) if callable(getattr(client, "with_wall", None)) else client


def _documents(root: Path) -> str:
    shown = []
    for name in ANSWER_READS:
        try:
            body = (root / name).read_text(errors="replace")
        except OSError:
            continue
        if len(body) > ANSWER_READ_CHARS:
            body = body[:ANSWER_READ_CHARS] + "\n[... cut here: the rest is not shown ...]"
        shown.append(f"=== {name} ===\n{body.strip()}\n=== end of {name} ===")
    return "\n\n".join(shown)


def answer_question(run_root: Path, question: str, *, ask: str = "", model: Any = None,
                    timeout_s: float | None = None) -> str:
    """One answer to a question asked at the approval gate, from the design, the brief and
    the strategy review given as text to one model call with no tools; :class:`ReplyError`
    saying why when there is none (no design yet, a failure, no answer in ``timeout_s``).
    Never a verdict: the caller records it and puts the same question again."""
    import threading

    root = Path(run_root)
    timeout_s = ANSWER_TIMEOUT_S if timeout_s is None else timeout_s
    if not (root / "design.md").is_file():
        raise ReplyError("there is no design.md to answer from yet")
    prompt_text = ANSWER_PROMPT.format(ask=" ".join(str(ask or "approve the design?").split())[:600],
                                       question=" ".join(question.split()), documents=_documents(root))
    work = root / ANSWER_DIR
    work.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()
    got: dict[str, Any] = {}

    def call() -> None:
        try:
            client = model if model is not None else _answer_client(root)
            if callable(getattr(client, "with_cancellation", None)):
                client = client.with_cancellation(stop)
            got["answer"] = client.complete(prompt_text, workdir=work, cwd=work)
        except BaseException as exc:  # noqa: BLE001 - any failure is said, never raised past the gate
            got["error"] = exc

    worker = threading.Thread(target=call, name="gate-answer", daemon=True)
    worker.start()
    worker.join(timeout_s)
    if worker.is_alive():
        stop.set()
        raise ReplyError(f"no answer came within {int(timeout_s)} s")
    if "error" in got:
        exc = got["error"]
        raise ReplyError(f"the answer call failed ({type(exc).__name__}: {' '.join(str(exc).split())[:300]})")
    text = " ".join(str(got.get("answer") or "").split())
    if not text:
        raise ReplyError("the answer call came back empty")
    if len(text) > ANSWER_CHARS:
        text = text[:ANSWER_CHARS - 1].rstrip() + "…"
    if "design.md" not in text and "does not cover" not in text.lower():
        text = f"{text} {UNCITED}"
    return text


def _still_waiting(gate: str, labels: list[str]) -> str:
    offered = " / ".join(labels) if labels else "approve it, or send it back"
    return f"The question {gate} is asked again, and still waits for your answer ({offered})."


def _answer_at_gate(root: Path, reading: Reading, place: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """A question at the gate: one bounded answer (`answer_question`), recorded in the
    intent ledger for the reviewers and the delivery, then the same question again. No
    verdict, whatever happens: a failure says why and the gate keeps waiting."""
    from refactory_dsh.steering import Ledger

    question = reading.question or " ".join(reading.text.split())
    ask = str(place.get("ask") or "")
    if not ask:
        try:
            ask = str(situation(root).get("ask") or "")
        except Exception:  # noqa: BLE001 - the ask only frames the answer
            ask = ""
    again = _still_waiting(reading.gate, reading.labels)
    ledger = Ledger(root)
    try:
        answer = answer_question(root, question, ask=ask)
    except ReplyError as exc:
        why = str(exc)
        ledger.note("info", f"{_asked_at(reading.gate)}{question}\n"
                            f"It could not be answered there ({why}); it decided nothing.", source=reading.source)
        return f"Couldn't answer that: {why}; ask again or send it back. {again}", {
            "question": question, "answer_error": why}
    ledger.note("info", f"{_asked_at(reading.gate)}{question}\n"
                        f"Answered there from the design (an answer, not a decision or a requirement): {answer}",
                source=reading.source)
    return f"Answer: {answer}\n{again}", {"question": question, "answer": answer}


def _asked_at(gate: str) -> str:
    return f"The person asked at {gate}: "


def answered_at_gate(run_root: Path, gate: str) -> list[str]:
    """The questions asked at ``gate`` since it was last answered, each with its answer
    or why there was none, as the intent ledger records them (`_answer_at_gate`): the
    question is put again with them shown."""
    from refactory_dsh.design_ops import _field
    from refactory_dsh.steering import Ledger

    found: list[str] = []
    for entry in Ledger(run_root).entries():
        if entry.get("kind") == "verdict" and _field(entry, "gate") == gate:
            found = []
        elif entry.get("kind") == "info" and str(entry.get("text", "")).startswith(_asked_at(gate)):
            found.append(str(entry["text"])[len(_asked_at(gate)):])
    return found


# ── the log ────────────────────────────────────────────────────────────────


def _save(run_root: Path, reading: Reading) -> None:
    path = Path(run_root) / LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(reading.to_dict()) + "\n")


def readings(run_root: Path) -> list[Reading]:
    """Every reading, in the order first read, each in its latest state."""
    path = Path(run_root) / LOG
    if not path.is_file():
        return []
    latest: dict[str, Reading] = {}
    for line in path.read_text().splitlines():
        try:
            data = json.loads(line)
        except ValueError:
            continue
        if isinstance(data, dict) and data.get("id"):
            latest[str(data["id"])] = Reading.from_dict(data)
    return list(latest.values())


def _round(run_root: Path, gate: str) -> str:
    """The round of the run a reply is read in: the question due, how many questions have
    been asked or answered so far, and the latest ask of this one. Any answer, or the
    question put again, moves it on, and a reply held for a yes in an earlier round has
    expired."""
    from refactory_dsh.design_ops import _field
    from refactory_dsh.steering import Ledger

    entries = Ledger(run_root).entries()
    marks = sum(1 for entry in entries if entry.get("kind") in ("verdict", "gate-visit"))
    visit = next((entry for entry in reversed(entries) if entry.get("kind") == "gate-visit"
                  and _field(entry, "gate") == gate), None) if gate else None
    return f"{gate}|{marks}|{_field(visit, 'review')[:16] if visit else ''}"


def _expire(run_root: Path, reading: Reading) -> None:
    reading.status = EXPIRED
    reading.echo = "That reply expired: the question was answered or moved on. Say it again."
    _save(run_root, reading)


def _current(run_root: Path, reading: Reading, place: dict[str, Any]) -> bool:
    """Whether a held reading still fits where the run is: the same question, same round."""
    gate = str(place.get("gate") or "")
    return reading.gate == gate and reading.round == _round(run_root, gate)


def waiting(run_root: Path, place: dict[str, Any], channel: str) -> Reading | None:
    """The reading said in ``channel`` that waits for the person's yes, while it still fits
    where the run is; one that no longer fits expires."""
    found = next((r for r in reversed(readings(run_root))
                  if r.status == PENDING and r.channel == channel), None)
    if found is None:
        return None
    if not _current(run_root, found, place):
        _expire(run_root, found)
        return None
    return found


def find(run_root: Path, identifier: str) -> Reading:
    for reading in readings(run_root):
        if reading.id == identifier:
            return reading
    raise ReplyError(f"no reply {identifier!r} in this run")


# ── the echo ───────────────────────────────────────────────────────────────


def _quote(text: str, limit: int = 80) -> str:
    one = " ".join(str(text).split())
    return f'"{one if len(one) <= limit else one[:limit - 1] + "…"}"'


def _corrections(reading: Reading) -> str:
    count = len(reading.corrections)
    if not count:
        return ""
    noun = "correction" if count == 1 else "corrections"
    return f"{count} {noun} ({', '.join(_quote(c) for c in reading.corrections)})"


def understood(reading: Reading) -> str:
    """What was understood, in plain words: the part of the echo before what happens."""
    said = _corrections(reading)
    if reading.action == "approve":
        asked = f"a note ({_quote(reading.question)})" if reading.question else ""
        withs = " and ".join(part for part in (said, asked) if part)
        return f"approve, with {withs}" if withs else "approve"
    if reading.action == "correct":
        return said or "a correction"
    if reading.action == "send_back":
        return f"send it back ({', '.join(_quote(c) for c in reading.corrections)})" if said else "send it back"
    if reading.action == "stop":
        return "pause the run"
    if reading.action == "resume":
        return "carry on"
    if reading.action == "question":
        return f"a question ({_quote(reading.question or reading.text)})"
    if reading.action == "delegate":
        where = {"run": "every question for the rest of the run",
                 "visit": f"{reading.gate or 'the question'}, this time it is asked"}.get(
            reading.scope, f"{reading.gate or 'the question'}, every time it is asked")
        return f"let the CEO decide {where}"
    if reading.action == "revoke":
        return "you decide again"
    return "deliver what exists now as a draft"


def echo(reading: Reading, then: str) -> str:
    """One line: ``Understood: <what>. <what happens>``."""
    return f"Understood: {understood(reading)}. {then}".strip()


# ── acting on a reading ────────────────────────────────────────────────────


def _owner_alive(root: Path) -> bool:
    from refactory_dsh.run_state import is_alive, owner_pid

    pid = owner_pid(root)
    return pid is not None and is_alive(pid)


def _note_corrections(root: Path, reading: Reading, *, source: str) -> list[str]:
    from refactory_dsh.steering import Ledger

    ledger = Ledger(root)
    if reading.action == "correct" and not reading.corrections:
        # A correction the judge could not cut out of the reply is the reply itself.
        reading.corrections = [" ".join(reading.text.split())]
    texts = reading.corrections
    for text in texts:
        ledger.note("correction", text, scope="product", source=source)
    return list(texts)


def _continue(root: Path, place: dict[str, Any], *, live: bool) -> dict[str, Any]:
    """After an answer at a gate given from outside the run: continue it when nothing is
    asking any more, as ``steer --resume`` does; a walked run names its own command."""
    if live or _owner_alive(root) and place.get("status") == "waiting_user":
        return {}  # the run is asking now, and reads the answer itself
    if place.get("walked"):
        try:
            config = json.loads((root / ".refactory/run-config.json").read_text())
        except (OSError, ValueError):
            config = {}
        command = str(config.get("resume_command") or "") if isinstance(config, dict) else ""
        return {"resume_command": command} if command else {}
    from refactory_dsh import graph_control

    try:
        return {"resumed": graph_control.request(root, "resume")}
    except (ValueError, OSError) as exc:
        return {"resume_error": str(exc)}


def _at_gate(root: Path, reading: Reading, place: dict[str, Any], *,
             live: dict[str, Any] | None) -> tuple[str, dict[str, Any]]:
    """Apply a reading at the `user` gate due: ``(what happens, what was recorded)``."""
    from refactory_dsh.steering import Ledger

    gate = reading.gate
    labels = [label.lower() for label in reading.labels]
    ledger = Ledger(root)

    by = {"by": CEO, "delegation": reading.delegation} if reading.delegation else {}

    def verdict(value: str) -> dict[str, Any]:
        if live is not None:
            entry = ledger.verdict(gate, value, review=str(live.get("review") or ""), answered=True, **by)
        else:
            entry = ledger.verdict(gate, value, **by)
        return {"verdict": value, "verdict_id": entry.get("id", "")}

    if reading.action in ("approve", "send_back"):
        value = APPROVE if reading.action == "approve" else SEND_BACK
        if value not in labels:
            raise ReplyError(f"this question does not take that answer; it takes {', '.join(labels)}")
        done = verdict(value)
        done["notes"] = _note_corrections(root, reading, source=CEO if reading.delegation else reading.source)
        if value == APPROVE and reading.question:
            # "Approve, but why X?": the approval stands; the question is its note, for the
            # reviewers and the delivery to see.
            ledger.note("info", f"The person approved {gate} and asked: {reading.question}",
                        source=CEO if reading.delegation else reading.source)
            done["asked"] = reading.question
        done.update(_continue(root, place, live=live is not None))
        then = "Going ahead." if value == APPROVE else "Redoing it."
        return then, done
    if reading.action == "correct":
        notes = _note_corrections(root, reading, source=reading.source)
        return ("Noted; it is applied when you approve. The question is still waiting for your "
                "answer."), {"notes": notes}
    if reading.action == "stop":
        if live is None and not _owner_alive(root):
            return "The run is already waiting here; nothing is lost.", {}
        from refactory_dsh import graph_control

        result = graph_control.request(root, "pause")
        return 'Paused here; nothing is lost. Say "go on" to carry on.', {"control": result}
    if reading.action == "resume":
        if place.get("status") == "paused":
            from refactory_dsh import graph_control

            return "Carrying on.", {"control": graph_control.request(root, "resume")}
        return "The question is still waiting: approve it, or send it back?", {}
    if reading.action == "deliver_draft":
        raise ReplyError("nothing is built yet, so there is no draft to deliver; the design is in "
                         "design.md. Approve it, send it back, or pause the run")
    if reading.action == "question":
        return _answer_at_gate(root, reading, place)
    return "The question is still waiting for your answer.", {}


def apply(run_root: Path, reading: Reading, *, live: dict[str, Any] | None = None) -> Reading:
    """Act on ``reading`` and record what it did. ``live`` is the gate's own request when
    the run asked the question itself (the gate bridge): the answer is then used at once,
    scoped to that review, as the bridge's ``answer`` records it."""
    root = Path(run_root)
    place = situation(root) if live is None else {
        "gate": reading.gate, "labels": reading.labels, "status": "waiting_user", "walked": False}
    if reading.gate != str(place.get("gate") or ""):
        reading.status = REFUSED
        reading.echo = echo(reading, "The run has moved on since; say it again.")
        _save(root, reading)
        raise ReplyError(reading.echo)
    try:
        if reading.channel == CEO and reading.action not in CEO_ACTIONS:
            _delegated(root, reading)
        if reading.action == "delegate":
            then, done = _delegate(root, reading)
        elif reading.action == "revoke":
            then, done = _revoke(root, reading)
        elif reading.gate:
            then, done = _at_gate(root, reading, place, live=live)
        else:
            then, done = _mid_run(root, reading, place)
    except ReplyError as exc:
        reading.status = REFUSED
        reading.echo = echo(reading, f"Not done: {exc}.")
        _save(root, reading)
        raise ReplyError(reading.echo) from exc
    reading.status, reading.applied = APPLIED, done
    reading.echo = _on_behalf(root, reading, then) if reading.delegation else echo(reading, then)
    _save(root, reading)
    return reading


# ── what the person handed to the CEO ──────────────────────────────────────


def _delegated(root: Path, reading: Reading) -> None:
    """The CEO's act at a question the person handed it, or refused. Records the
    delegation's id on the reading."""
    from refactory_dsh import delegation

    found = delegation.covering(root, reading.gate, _round(root, reading.gate)) \
        if reading.action in DELEGABLE else None
    if found is None:
        raise ReplyError(_only_the_person(reading))
    reading.delegation = found.id


def _on_behalf(root: Path, reading: Reading, then: str) -> str:
    """The CEO's act under a delegation, said back as done for the person."""
    from refactory_dsh import delegation

    given = next((d for d in delegation.all_of(root) if d.id == reading.delegation), None)
    at = given.at[11:16] if given is not None and len(given.at) >= 16 else "?"
    where = (given.gate if given is not None and given.gate else "every question") if given else "?"
    verb = {"approve": "approved", "send_back": "sent it back"}.get(reading.action, reading.action)
    said = _corrections(reading)
    return (f"CEO {verb} on your behalf (you delegated {where} at {at}){': with ' + said if said else ''}. "
            f"{then}").strip()


def _user_gate(root: Path) -> str:
    """The run's one person's question, for a delegation said while none is waiting."""
    nodes = (_lowered(root).get("nodes") or {})
    gates = [node for node, body in nodes.items() if isinstance(body, dict)
             and body.get("_type") == "GateNode" and body.get("evaluator_type") == "user"]
    if len(gates) != 1:
        raise ReplyError("say which question to hand over, or hand over every question for the rest of the run")
    return gates[0]


def _delegate(root: Path, reading: Reading) -> tuple[str, dict[str, Any]]:
    from refactory_dsh import delegation

    gate = "" if reading.scope == "run" else (reading.gate or _user_gate(root))
    if reading.scope == "visit" and not reading.gate:
        raise ReplyError("no question is waiting, so there is no \"this time\" to hand over")
    given = delegation.give(root, reading.scope, gate, _round(root, gate), reply_id=reading.id)
    where = "every question" if reading.scope == "run" else gate
    return (f"The CEO may now approve or send back {where} for you, until you say you'll decide "
            "again."), {"delegation": given.id}


def _revoke(root: Path, reading: Reading) -> tuple[str, dict[str, Any]]:
    from refactory_dsh import delegation

    taken = delegation.revoke(root, reply_id=reading.id)
    if not taken:
        return "Nothing was handed to the CEO.", {}
    return "The CEO no longer decides for you.", {"revoked": [d.id for d in taken]}


def _where_a_correction_goes(root: Path) -> str:
    """What becomes of a correction given while no question waits, in plain words: built
    into the design before the builder's next round once the design is approved
    (`design_ops.late_correction_notice`), too late once the run is past its final review,
    and otherwise part of what every step from here works from."""
    from refactory_dsh.design_ops import late_correction_notice

    notice = late_correction_notice(root)
    if notice is None:
        return "Every step from here works with it."
    if notice.get("applied"):
        return ("The design is already approved, so it goes into the design before the builder's "
                "next round, and the run does not finish until it is built.")
    return ("This run is past its final review, so it will not build it; follow its pull request "
            "up with a refine run that says it.")


def _status_words(place: dict[str, Any]) -> str:
    status = str(place.get("status") or "")
    words = {"executing": "working", "ready": "working", "waiting_user": "waiting for you",
             "paused": "paused", "refused": "stopped, waiting for you", "done": "finished",
             "halted": "stopped", "failed": "stopped on a failure"}
    return f"The run is {words.get(status, status or 'not started')}."


def _pause(root: Path, place: dict[str, Any]) -> dict[str, Any]:
    """Pause the run now, keeping everything: the steps running are stopped, not failed,
    and run again, told what they had done, when it carries on (`interruption`). The
    spine aborts them at once (its ``pause-now`` control); a walked run is stopped, with
    the marker that tells its walker the stop was this pause."""
    if place.get("walked"):
        import os
        import signal
        import time

        from refactory_dsh import interruption
        from refactory_dsh.run_state import is_alive, owner_pid

        pid = owner_pid(root)
        if pid is None or not is_alive(pid):
            raise ReplyError("the run is not running, so there is nothing to pause")
        marker = root / interruption.PAUSE_REQUESTED
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({"by": "person"}))
        # The walker takes the interrupt as this pause (the marker says so) and stops the
        # step it is in; it is given a moment to record that before this returns.
        os.kill(pid, signal.SIGINT)
        deadline = time.monotonic() + 30
        while is_alive(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        return {"stopped": {"pid": pid, "stopped": not is_alive(pid)}}
    from refactory_dsh import graph_control

    return {"control": graph_control.request(root, "pause-now")}


def _resume(root: Path, place: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    status = str(place.get("status") or "")
    if status in ("done", "halted"):
        raise ReplyError("the run has finished; there is nothing to carry on")
    if _owner_alive(root) and status != "paused":
        return "It is not paused; it carries on.", {}
    return "Carrying on.", _continue(root, {**place, "status": status}, live=False)


def _mid_run(root: Path, reading: Reading, place: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Apply a reading while no question is waiting: a correction is the person's word for
    every step from now on (and for the design, once it is approved); a pause and a
    resume are the run's controls; a question is for whoever drives the run."""
    from refactory_dsh.steering import Ledger

    if reading.action == "correct" or (reading.action == "approve" and reading.corrections):
        notes = _note_corrections(root, reading, source=reading.source)
        return _where_a_correction_goes(root), {"notes": notes}
    if reading.action == "approve":
        Ledger(root).note("info", " ".join(reading.text.split()), source=reading.source)
        return "Nothing is waiting for your approval right now; noted.", {"note": "info"}
    if reading.action == "question":
        return _status_words(place), {}
    if reading.action == "stop":
        if str(place.get("status") or "") in ("done", "halted"):
            raise ReplyError("the run has finished; there is nothing to pause")
        return ('Paused now: the steps that were running are stopped and their work is kept. '
                'Say "go on" to carry on.'), _pause(root, place)
    if reading.action == "resume":
        return _resume(root, place)
    if reading.action == "send_back":
        return _send_back(root, reading, place)
    return _deliver_draft(root, place)


# ── reopening the run: a send-back or a draft while it works ───────────────


def _lowered(root: Path) -> dict[str, Any]:
    """The run's own lowered graph, as both runtimes installed it (``graphs/``)."""
    found = sorted((root / "graphs").glob("*.graph.json"))
    if len(found) != 1:
        raise ReplyError("the run's graph cannot be read, so it cannot be reopened")
    graph = json.loads(found[0].read_text())
    if not isinstance(graph, dict):
        raise ReplyError("the run's graph cannot be read, so it cannot be reopened")
    return graph


def _after(graph: dict[str, Any], start: str) -> set[str]:
    """``start`` and every node reachable from it, loops included."""
    edges = [edge for edge in graph.get("edges") or [] if isinstance(edge, dict)]
    nodes = graph.get("nodes") or {}
    seen, todo = {start}, [start]
    while todo:
        node = todo.pop()
        body = nodes.get(node) if isinstance(nodes, dict) else None
        targets = [str(edge.get("target")) for edge in edges if edge.get("source") == node]
        if isinstance(body, dict):
            targets += [str(target) for target in (body.get("targets") or [])]
        for target in targets:
            if target not in seen:
                seen.add(target)
                todo.append(target)
    return seen


def _completed(root: Path) -> list[str]:
    from refactory_dsh.run_state import _status_record

    completed = _status_record(root).get("completed")
    return [str(node) for node in completed] if isinstance(completed, list) else []


def _approval_gate(root: Path, graph: dict[str, Any]) -> str:
    """The `user` gate the run already went on from: the approval a send-back reopens."""
    nodes = graph.get("nodes") or {}
    passed = [node for node in _completed(root)
              if isinstance(nodes.get(node), dict) and nodes[node].get("_type") == "GateNode"
              and nodes[node].get("evaluator_type") == "user"]
    if not passed:
        raise ReplyError("nothing has been approved yet, so there is nothing to send back; say what "
                         "to change and every step from here works with it")
    return passed[-1]


def _draft_step(graph: dict[str, Any]) -> str:
    """The step a draft is delivered from: where the build loop's ``draft`` edges lead."""
    targets = {str(edge.get("target")) for edge in graph.get("edges") or []
               if isinstance(edge, dict) and edge.get("condition") == "draft"}
    if len(targets) != 1:
        raise ReplyError("this run has no way to deliver a draft")
    return targets.pop()


def _draft(root: Path, *, restore: bool) -> dict[str, Any] | None:
    """What a draft of the run delivers: its latest applied commit with current check
    evidence, as a limit stop makes one (`design_ops._draft_for_stop`); None when there
    is none. With ``restore``, the receipts that stop restores are put back first."""
    from refactory_dsh.design_ops import _draft_for_stop
    from refactory_dsh.nn import RunContext

    try:
        facts = json.loads((root / "facts.json").read_text())
    except (OSError, ValueError):
        return None
    ctx = RunContext(root, facts=facts if isinstance(facts, dict) else {}, knobs=_run_knobs(root),
                     enforce_writes=False)
    try:
        return _draft_for_stop(ctx, ValueError("the person asked for what exists now"), restore=restore)
    except (OSError, ValueError):
        return None


def _run_knobs(root: Path) -> dict[str, Any]:
    """The run's knobs, as its steps see them: a walked run's progress record keeps them;
    a spine run's steps get them from the owner's environment, so its check evidence's
    own record of the settings it was taken under stands for them. The report step checks
    the evidence again with the run's real knobs before anything is delivered."""
    from refactory_dsh.authoring_evidence import EVIDENCE
    from refactory_dsh.nn.executor.walker import PROGRESS

    try:
        knobs = json.loads((root / PROGRESS).read_text()).get("knobs")
        if isinstance(knobs, dict) and knobs:
            return knobs
    except (OSError, ValueError, AttributeError):
        pass
    try:
        settings = json.loads((root / EVIDENCE).read_text()).get("settings")
    except (OSError, ValueError, AttributeError):
        return {}
    return dict(settings) if isinstance(settings, dict) else {}


def _wait_paused(root: Path, *, timeout_s: float = 300) -> None:
    """Until the owner has applied the pause (or has gone): its steps are stopped."""
    import time

    from refactory_dsh.run_state import spine_status

    deadline = time.monotonic() + timeout_s
    while _owner_alive(root) and spine_status(root) not in ("paused", "done", "halted", "failed"):
        if time.monotonic() > deadline:
            raise ReplyError("the run did not pause in time; nothing was changed. Try again")
        time.sleep(0.2)


def _reopen(root: Path, place: dict[str, Any], target: str, prepare: Any) -> dict[str, Any]:
    """Stop the run, ``prepare`` what the reopened step needs, and go on from ``target``.

    The spine: a live owner is paused now (`pause-now`), then the reopen and a resume are
    queued for it, which it applies together at its boundary; a stopped one is given the
    reopen and started again. A walked run: stopped, its progress record moved to
    ``target`` (and what follows it no longer counted done), and its resume command named.
    """
    from refactory_dsh import graph_control

    stopped = str(place.get("status") or "") in ("paused", "refused", "halted", "failed", "done")
    if place.get("walked"):
        if _owner_alive(root) and not stopped:
            _pause(root, place)
        prepared = prepare()
        _set_aside_reopened(root, target)
        _move_walked(root, target, prepared)
        return {"reopened": target, **_continue(root, {**place, "status": "paused"}, live=False)}
    done: dict[str, Any] = {"reopened": target}
    if _owner_alive(root) and not stopped:
        done["paused"] = graph_control.request(root, "pause-now")
        _wait_paused(root)
    prepared = prepare()
    if prepared:
        from refactory_dsh.run import update_facts

        update_facts(root, prepared)
    _set_aside_reopened(root, target)
    graph_control.request(root, "reopen", node=target)
    if _owner_alive(root):
        done.update(_resume_live(root))
    else:
        done.update(_continue(root, {**place, "status": "paused"}, live=False))
    return done


def _resume_live(root: Path, *, grace_s: float = 10) -> dict[str, Any]:
    """Resume a spine run whose owner was alive at the pause. A driven owner applies the
    queued controls at its next step; a headless owner ends on a pause without reading
    them, so once it has gone the run is started again (`graph_control` resume)."""
    import time

    from refactory_dsh import graph_control

    result = graph_control.request(root, "resume")
    if "pid" in result:
        return {"resumed": result}
    queued = root / ".refactory" / "graph-controls"
    deadline = time.monotonic() + grace_s
    while time.monotonic() < deadline and _owner_alive(root) and any(queued.glob("*.json")):
        time.sleep(0.2)
    if not _owner_alive(root) and any(queued.glob("*.json")):
        return {"resumed": graph_control.request(root, "resume")}
    return {"control": result}


def _set_aside_reopened(root: Path, target: str) -> None:
    """A step the pause stopped that the reopen runs again from scratch (it follows
    ``target``) does not carry on from its stopped work: that work was for what is being
    redone. Its workspace is moved under ``.refactory/set-aside/``, not deleted, and it is
    not told it was interrupted."""
    import shutil
    from datetime import datetime, timezone

    from refactory_dsh import interruption
    from refactory_dsh.workspace import ROOT, _slug

    after = _after(_lowered(root), target)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    import hashlib

    aside = root / ".refactory" / "set-aside" / stamp
    for node in interruption.marked(root) & after:
        interruption.take(root, node)
        # Its delivery record went with the pause's stop: the step runs afresh.
        record = root / ".refactory/agent-delivery/pending" / (hashlib.sha256(node.encode()).hexdigest() + ".json")
        if record.is_file():
            (aside / "pending").mkdir(parents=True, exist_ok=True)
            record.rename(aside / "pending" / record.name)
        kept = root / ROOT / _slug(node)
        if kept.is_dir():
            (aside / "workspaces").mkdir(parents=True, exist_ok=True)
            shutil.move(str(kept), str(aside / "workspaces" / _slug(node)))
    from refactory_dsh.recovery import prune_set_aside

    prune_set_aside(root)


def _move_walked(root: Path, target: str, facts: dict[str, Any] | None) -> None:
    """A stopped walked run goes on from ``target``: its progress record names it, and
    ``target`` and what follows it are no longer counted done."""
    from refactory_dsh.nn.executor.walker import PROGRESS

    path = root / PROGRESS
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise ReplyError("the run's progress cannot be read, so it cannot be reopened") from exc
    after = _after(_lowered(root), target)
    record.update(node=target, error=None, outcome="pending")
    record["completed"] = [node for node in record.get("completed") or [] if node not in after]
    if facts:
        record["facts"] = {**(record.get("facts") or {}), **facts}
    path.write_text(json.dumps(record))
    if facts:
        from refactory_dsh.run import update_facts

        update_facts(root, facts)


def _send_back(root: Path, reading: Reading, place: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The design sent back while the run builds: the run stops, and the approval question
    is put again with the person's send-back already given -- so it routes as a send-back
    at the question does (``classify_reloop`` sorts it), with their words as its feedback."""
    graph = _lowered(root)
    gate = _approval_gate(root, graph)
    labels = [str(edge.get("condition")).lower() for edge in graph.get("edges") or []
              if isinstance(edge, dict) and edge.get("source") == gate and edge.get("condition")]
    if SEND_BACK not in labels:
        raise ReplyError("that question does not take a send-back")
    if not reading.corrections:
        reading.corrections = [" ".join(reading.text.split())]

    def prepare() -> None:
        from refactory_dsh.steering import Ledger

        Ledger(root).verdict(gate, SEND_BACK)
        _note_corrections(root, reading, source=reading.source)

    done = _reopen(root, place, gate, prepare)
    done["notes"] = list(reading.corrections)
    return "The run stopped; the design is being redone.", done


def _deliver_draft(root: Path, place: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """What exists, delivered as a draft while the run works: the latest commit whose
    check ran, as a draft (a draft pull request, or a package kept and not installed),
    listing what is unresolved. Refused, before anything stops, when nothing checked has
    been built yet."""
    graph = _lowered(root)
    step = _draft_step(graph)
    if _draft(root, restore=False) is None:
        raise ReplyError("nothing checked has been built yet, so there is no draft to deliver; "
                         "say \"go on\" or wait for the first check")

    def prepare() -> dict[str, Any]:
        draft = _draft(root, restore=True)
        if draft is None:
            raise ReplyError("what was built changed while the run stopped, so there is no checked "
                             "draft now; say \"go on\" to carry on")
        return {"draft_delivery": draft}

    done = _reopen(root, place, step, prepare)
    return "The run stopped; what exists is being delivered as a draft.", done


# ── the one entry ──────────────────────────────────────────────────────────


def _bare(text: str) -> str:
    return re.sub(r"[\s.!]+$", "", " ".join(text.split()).lower())


def _only_the_person(reading: Reading | None = None) -> str:
    what = understood(reading) if reading is not None else "confirm or decline"
    return f"Only the person can {what}; ask them, and they say it themselves"


def _already_read(run_root: Path, body: str) -> Reading | None:
    """A reading of the same words the person said in their own channel: the CEO passing
    a line on that the run already read (a chat line, say) would read it twice."""
    said = _norm(body)
    return next((r for r in reversed(readings(run_root))
                 if r.channel != CEO and _norm(r.text) == said), None)


def respond(run_root: Path, text: str, *, source: str = "user-relayed", channel: str = "cli",
            live: dict[str, Any] | None = None, model: Any = None) -> Reading:
    """Read ``text`` said in ``channel`` and act on it, or hold it for the person's yes.

    A bare yes or no answers only the reading held in the same channel, for the same
    question in the same round (`waiting`). Saying a held request again holds it again: only
    an explicit yes applies it. The CEO's channel (`CEO`) may add a note or ask a question,
    never decide, confirm or decline (`CEO_ACTIONS`), and never passes on words the run
    already read from the person. ``live`` is the gate's request when the run itself is
    asking (see :func:`apply`).
    """
    root = Path(run_root)
    if channel not in CHANNELS:
        raise ReplyError(f"unknown channel {channel!r}")
    body = " ".join(str(text or "").split())
    if not body:
        raise ReplyError("an empty reply says nothing")
    place = situation(root) if live is None else {
        "gate": str(live.get("gate") or ""), "labels": [str(x) for x in live.get("labels") or []],
        "ask": str(live.get("ask") or ""), "status": "waiting_user", "walked": False}
    bare = _bare(body)
    if channel == CEO:
        if bare in YES or bare in NO:
            from refactory_dsh import delegation

            own = waiting(root, place, CEO)
            if own is None or delegation.covering(root, own.gate, own.round) is None:
                raise ReplyError(_only_the_person())
            return confirm(root, own.id, channel=CEO, live=live) if bare in YES else decline(
                root, own.id, channel=CEO)
        earlier = _already_read(root, body)
        if earlier is not None:
            raise ReplyError(f"the person's words were already read (reply {earlier.id}, {earlier.status}): "
                             "do not pass them on again")
    held = waiting(root, place, channel)
    if held is not None and bare in YES:
        return confirm(root, held.id, channel=channel, live=live)
    if held is not None and bare in NO:
        return decline(root, held.id, channel=channel)
    reading = judge(root, body, place, source=source, model=model)
    reading.channel, reading.round = channel, _round(root, reading.gate)
    if held is not None:
        held.status = REPLACED
        _save(root, held)
    if channel == CEO and reading.action not in CEO_ACTIONS:
        try:
            _delegated(root, reading)
        except ReplyError:
            reading.status = REFUSED
            reading.echo = echo(reading, f"Not done: {_only_the_person(reading)}.")
            _save(root, reading)
            raise ReplyError(reading.echo) from None
    if reading.needs_confirmation():
        reading.echo = echo(reading, "Do that? (yes/no)")
        _save(root, reading)
        return reading
    return apply(root, reading, live=live)


_CHANNEL_NAMES = {"cli": "the terminal command", "panel": "the panel", "chat": "the run's chat",
                  "gate": "the question", "ceo": "the CEO's session"}


def _held(run_root: Path, identifier: str, channel: str, place: dict[str, Any] | None) -> Reading:
    """The reading ``identifier`` held for a yes, answerable from ``channel`` now: the
    person's, in the channel it was said in; the CEO only its own, at a question the
    person handed it."""
    reading = find(run_root, identifier)
    if channel == CEO:
        from refactory_dsh import delegation

        if reading.channel != CEO or delegation.covering(run_root, reading.gate, reading.round) is None:
            raise ReplyError(_only_the_person())
    if reading.status != PENDING:
        raise ReplyError(f"that reply was already {reading.status}")
    if reading.channel != channel:
        raise ReplyError(f"that reply was said in {_CHANNEL_NAMES.get(reading.channel, reading.channel)}; "
                         "answer it there")
    if place is not None and not _current(run_root, reading, place):
        _expire(run_root, reading)
        raise ReplyError(reading.echo.replace("That reply expired", "That reply has expired"))
    return reading


def confirm(run_root: Path, identifier: str, *, channel: str = "cli",
            live: dict[str, Any] | None = None) -> Reading:
    """Apply the reading held for a yes: the person's yes, in the channel it was said in."""
    place = situation(Path(run_root)) if live is None else {"gate": str(live.get("gate") or "")}
    reading = _held(Path(run_root), identifier, channel, place)
    return apply(run_root, reading, live=live)


def decline(run_root: Path, identifier: str, *, channel: str = "cli") -> Reading:
    reading = _held(Path(run_root), identifier, channel, None)
    reading.status = DECLINED
    reading.echo = "Okay, not doing that. Say what you want instead."
    _save(run_root, reading)
    return reading


def noted_at_gate(run_root: Path, gate: str) -> list[str]:
    """The person's corrections given while ``gate`` has been asking (since its first ask
    after the last answer), and those given after what it shows was last written:
    applied when they approve, so the question shows them."""
    from refactory_dsh.design_ops import _field, _persons, _said_since_written
    from refactory_dsh.steering import Ledger

    asking = False
    noted: list[str] = []
    recent: list[dict[str, Any]] = []
    elsewhere = False
    for entry in Ledger(run_root).entries():
        kind = entry.get("kind", "")
        if kind == "verdict":
            asking, noted, recent, elsewhere = False, [], [], False
        elif kind == "gate-visit":
            if _field(entry, "gate") == gate and not asking:
                asking, noted = True, [said["text"] for said in _said_since_written(recent, entry)]
            elif _field(entry, "gate") != gate:
                recent, elsewhere = [], True
        elif kind in ("correction", "constraint") and _persons(entry):
            if not asking and not elsewhere:
                recent.append(entry)
            elif entry["text"] not in noted:
                noted.append(entry["text"])
    return noted if asking else []


__all__ = ["ACTIONS", "CEO", "CHANNELS", "COSTLY", "LOG", "Reading", "ReplyError", "answer_question",
           "answered_at_gate", "apply", "confirm", "decline", "echo", "judge", "noted_at_gate", "parse",
           "readings", "respond", "situation", "waiting"]
