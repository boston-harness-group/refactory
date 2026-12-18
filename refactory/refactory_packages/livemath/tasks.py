"""LiveMathematicianBench Task.

Loads items from qa_*_final.json files, normalises them as SkillOpt's
dataloader does, and verifies solver passes with SkillOpt's evaluator logic.

Ported from SkillOpt (MIT) — skillopt/envs/livemathematicianbench/dataloader.py.
"""
from __future__ import annotations

import glob as _glob
import json
import os
from pathlib import Path
from typing import Any, Mapping

from refactory_dsh.task import VerifyResult
from refactory_dsh.tasks import Dataset, Metric, ScorerOutput, Task, Verdict

from .grading import evaluate, normalize_label as _normalize_label, parse_choice_label
from .shuffling import shuffle_item_choices

# Ported from skillopt/envs/livemathematicianbench/dataloader.py:16 (MIT)
_CHOICE_LABELS = ["A", "B", "C", "D", "E", "F", "G"]


# ── Raw data loading utilities ported from SkillOpt dataloader.py ────────


# Ported from skillopt/envs/livemathematicianbench/dataloader.py:39-61 (MIT)
def _coerce_choices(raw_choices: Any) -> list[dict]:
    if isinstance(raw_choices, list):
        choices: list[dict] = []
        for idx, item in enumerate(raw_choices):
            if isinstance(item, dict):
                label = str(item.get("label") or _CHOICE_LABELS[idx]).strip()
                text = str(item.get("text") or item.get("content") or "").strip()
            else:
                label = _CHOICE_LABELS[idx]
                text = str(item).strip()
            if text:
                choices.append({"label": label, "text": text})
        return choices

    if isinstance(raw_choices, dict):
        labels = sorted(raw_choices.keys())
        return [
            {"label": str(label).strip(), "text": str(raw_choices[label]).strip()}
            for label in labels
            if str(raw_choices[label]).strip()
        ]

    return []


# Ported from skillopt/envs/livemathematicianbench/dataloader.py:64-70 (MIT)
def _coerce_theorem_types(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    if raw is None:
        return []
    text = str(raw).strip()
    return [text] if text else []


# Ported from skillopt/envs/livemathematicianbench/dataloader.py:77-120 (MIT)
def _normalize_item(item: dict, row_idx: int, source_path: str) -> dict:
    mcq = item.get("mcq", {}) if isinstance(item.get("mcq"), dict) else {}
    question = str(mcq.get("question") or item.get("question") or "").strip()
    choices = _coerce_choices(mcq.get("choices") or item.get("choices") or [])
    correct = mcq.get("correct_choice") or item.get("correct_choice") or {}

    if isinstance(correct, dict):
        correct_label = _normalize_label(correct.get("label", ""))
        correct_text = str(correct.get("text") or "").strip()
    else:
        correct_label = _normalize_label(correct)
        correct_text = ""

    choice_by_label = {
        _normalize_label(choice["label"]): choice["text"]
        for choice in choices
    }
    if correct_label and not correct_text:
        correct_text = choice_by_label.get(correct_label, "")
    if correct_label and correct_text and correct_label not in choice_by_label:
        choices.append({"label": correct_label, "text": correct_text})
        choices.sort(
            key=lambda choice: _CHOICE_LABELS.index(choice["label"])
            if choice["label"] in _CHOICE_LABELS
            else len(_CHOICE_LABELS)
        )
        choice_by_label[correct_label] = correct_text

    month = str(item.get("month") or "").strip()
    item_no = item.get("no", row_idx + 1)
    item_id = f"{month}:{item_no}" if month else str(item_no)

    return {
        "id": item_id,
        "month": month,
        "no": item_no,
        "paper_link": str(item.get("paper_link") or "").strip(),
        "theorem": str(item.get("theorem") or "").strip(),
        "sketch": str(item.get("sketch") or "").strip(),
        "theorem_type": _coerce_theorem_types(item.get("theorem_type")),
        "question": question,
        "choices": choices,
        "correct_choice": {
            "label": correct_label,
            "text": correct_text,
        },
        "source_path": source_path,
    }


# Ported from skillopt/envs/livemathematicianbench/dataloader.py:24-36 (MIT)
def _iter_monthly_files(data_path: str) -> list[str]:
    if not data_path:
        return []
    if os.path.isfile(data_path):
        return [data_path]
    if os.path.isdir(data_path):
        nested = _glob.glob(
            os.path.join(data_path, "**", "qa_*_final.json"),
            recursive=True,
        )
        flat = _glob.glob(os.path.join(data_path, "qa_*_final.json"))
        return sorted(set(nested + flat))
    return []


#: The choice that marks LiveMathematicianBench's known shortcut: it is the correct answer in
#: every item that offers it (85 of SkillOpt's 177), so a harness can score by spotting it
#: rather than by doing the mathematics. Those items are never loaded (`load_items`): no run,
#: split or tool can use them. The clean split (train 35, val 17, test 40) is what remains.
SHORTCUT_CHOICE = "one of the remaining options is correct, but a stronger result can be proven"


def _plain(text: Any) -> str:
    return " ".join(str(text or "").lower().split()).rstrip(".")


def is_shortcut_item(item: dict) -> bool:
    """Whether ``item`` (normalised) offers the shortcut choice (`SHORTCUT_CHOICE`)."""
    return any(_plain(choice.get("text")) == SHORTCUT_CHOICE for choice in item.get("choices") or ())


# Ported from skillopt/envs/livemathematicianbench/dataloader.py:123-143 (MIT); items offering
# the shortcut choice are left out (`SHORTCUT_CHOICE`).
def load_items(data_path: str) -> list[dict]:
    """Load and normalise LiveMathematicianBench items from JSON files."""
    files = _iter_monthly_files(data_path)
    if not files:
        raise ValueError(
            "LiveMathematicianBench requires data_path to be a qa_*_final.json file "
            "or a directory containing monthly qa_*_final.json files."
        )

    items: list[dict] = []
    for path in files:
        with open(path) as f:
            raw = json.load(f)
        if not isinstance(raw, list):
            raise ValueError(f"Expected JSON array in {path}, got {type(raw).__name__}")
        for row_idx, item in enumerate(raw):
            norm = _normalize_item(item, row_idx=row_idx, source_path=path)
            if norm["question"] and norm["choices"] and norm["correct_choice"]["label"] \
                    and not is_shortcut_item(norm):
                items.append(norm)
    if not items:
        raise ValueError(f"No valid LiveMathematicianBench items loaded from {data_path}")
    return items


# ── Dataset ──────────────────────────────────────────────────────────────


class LiveMathDataset(Dataset):
    """LiveMathematicianBench items with per-seed choice shuffling."""

    inputs = ("question", "choices", "theorem_type")
    answer = "correct_choice"

    def __init__(self, data_path: str, shuffle_choices: bool = True) -> None:
        self._data_path = data_path
        self.shuffle = shuffle_choices
        self._items: list[dict] | None = None

    def _load(self) -> list[dict]:
        if self._items is None:
            self._items = load_items(self._data_path)
        return self._items

    def __len__(self) -> int:
        return len(self._load())

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self._load()[index]
        correct_choice = item["correct_choice"]
        return {
            "id": item["id"],
            "label": _normalize_label(correct_choice["label"]),
            "label_text": correct_choice["text"],
            "question": item["question"],
            "choices": item["choices"],
            "correct_choice": correct_choice,
            "theorem": item.get("theorem", ""),
            "sketch": item.get("sketch", ""),
            "theorem_type": item.get("theorem_type", []),
        }

    def transform(self, item: dict[str, Any], seed: int) -> dict[str, Any]:
        if not self.shuffle:
            return item
        shuffled = shuffle_item_choices(item, seed)
        correct_choice = shuffled["correct_choice"]
        return {
            "id": shuffled["id"],
            "label": _normalize_label(correct_choice["label"]),
            "label_text": correct_choice["text"],
            "question": shuffled["question"],
            "choices": shuffled["choices"],
            "correct_choice": correct_choice,
            "theorem": shuffled.get("theorem", ""),
            "sketch": shuffled.get("sketch", ""),
            "theorem_type": shuffled.get("theorem_type", []),
        }


# ── Scorer ───────────────────────────────────────────────────────────────


def _livemath_score(item: dict, output: ScorerOutput) -> Verdict:
    if not output.reply:
        return Verdict(score=0.0, passed=False)
    result = evaluate(
        output.reply,
        item["correct_choice"],
        item["choices"],
    )
    return Verdict(
        passed=bool(result["em"]),
        score=result["em"],
        prediction=result["predicted_label"],
    )


def _livemath_reply_correct(
    reply: str, metadata: Mapping[str, Any],
) -> bool | None:
    choices = list(metadata.get("choices") or [])
    correct = metadata.get("correct_choice") or {}
    label = parse_choice_label(str(reply or ""), choices)
    valid = {_normalize_label(choice.get("label", "")) for choice in choices}
    if label not in valid or not correct:
        return None
    return label == _normalize_label(correct.get("label", ""))


def _livemath_item_meta(metadata: Mapping[str, Any]) -> dict[str, Any]:
    from .skillopt_view import task_type

    return {"task_type": task_type(metadata)}


# ── Task ─────────────────────────────────────────────────────────────────


class LiveMathTask(Task):
    """LiveMathematicianBench Task — loads items and grades solver passes.

    Configuration defaults match SkillOpt's configs/livemathematicianbench/default.yaml:
    - shuffle_choices=True  (default.yaml:20)

    use_theorem / use_sketch (default.yaml:21-22) are not ported: the theorem states
    the correct option, so no node ever sees it or its sketch.
    """

    name = "livemath"
    # As graded by `_livemath_score`: `grading.evaluate`'s ``em``, 1.0 when the choice
    # label `parse_choice_label` reads from the reply is the correct choice's, else 0.0;
    # an empty reply is 0.0.
    metrics = {"exact_match": Metric(
        "1 when the choice read from the reply (by its label, or by its text) is the "
        "correct one, else 0 (an empty reply, or one no choice can be read from, is 0)",
        "maximize")}
    item_fields = ("question", "choices", "theorem_type")
    graded_files = ("answer.txt",)
    grader_fields = ("correct_choice", "label", "label_text", "theorem", "sketch")
    item_metadata = ("task_type",)
    _reads_replies = True
    _reply_correct_fn = staticmethod(_livemath_reply_correct)
    _item_meta_fn = staticmethod(_livemath_item_meta)

    @property
    def shuffle_choices(self) -> bool:
        return self._dataset.shuffle

    @shuffle_choices.setter
    def shuffle_choices(self, value: bool) -> None:
        self._dataset.shuffle = value

    def __init__(
        self,
        data_path: str | None = None,
        shuffle_choices: bool = True,   # configs/livemathematicianbench/default.yaml:20
    ) -> None:
        data_path = data_path or os.environ.get("LIVEMATH_DATA_PATH", "")
        super().__init__(
            LiveMathDataset(data_path, shuffle_choices=shuffle_choices),
            scorer=_livemath_score,
            reply_correct_fn=_livemath_reply_correct,
            item_meta_fn=_livemath_item_meta,
        )
