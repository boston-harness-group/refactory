"""Verbatim-copy detection: refuse edits that embed train-item input text.

A deterministic, model-free check that runs before the integrity judge.
"""
from __future__ import annotations

import string
from typing import Any, Mapping, Sequence

from .request.edits import _map_text

REFUSAL_CODE = "E-copy"

_PUNCT_TABLE = str.maketrans("", "", string.punctuation)


def _normalise(text: str) -> list[str]:
    """Lowercase, strip punctuation, collapse whitespace, return word list."""
    return text.lower().translate(_PUNCT_TABLE).split()


def _item_input_texts(records: Sequence[Mapping[str, Any]]) -> list[tuple[str, str]]:
    """(item_id, input_text) for each train record that carries an input field."""
    from .request.items import TRAJECTORY_INPUT_KEYS

    seen: set[str] = set()
    out: list[tuple[str, str]] = []
    for record in records:
        item_id = str(record.get("id") or "")
        if item_id in seen:
            continue
        seen.add(item_id)
        meta = record.get("metadata") if isinstance(record.get("metadata"), Mapping) else {}
        for key in TRAJECTORY_INPUT_KEYS:
            value = meta.get(key)
            if value and isinstance(value, str):
                out.append((item_id, value))
                break
    return out


def _edit_texts(edits: Sequence[Mapping[str, Any]]) -> list[str]:
    """Free text from proposal edits (knob values, prompts, code, patches)."""
    found: list[str] = []
    for edit in edits:
        if not isinstance(edit, Mapping):
            continue
        _map_text(dict(edit), lambda text: found.append(text) or text)
    return found


def _parent_ngrams(parent_state: Mapping[str, Any], threshold: int) -> set[tuple[str, ...]]:
    """All n-grams of length *threshold* from every text in the parent state."""
    found: list[str] = []
    for key in ("knobs", "nodes"):
        section = parent_state.get(key)
        if isinstance(section, dict):
            _map_text(section, lambda text: found.append(text) or text, structured=False)
    words = _normalise(" ".join(found))
    ngrams: set[tuple[str, ...]] = set()
    for i in range(len(words) - threshold + 1):
        ngrams.add(tuple(words[i:i + threshold]))
    return ngrams


def _has_consecutive_match(text_words: list[str], item_words: list[str],
                           threshold: int) -> str | None:
    """Return the matched run if *text_words* contains *threshold*+ consecutive
    words from *item_words*; else ``None``.  Word-level: each word must match
    exactly (no partial prefix matches)."""
    if len(item_words) < threshold or len(text_words) < threshold:
        return None
    item_ngrams: set[tuple[str, ...]] = set()
    for i in range(len(item_words) - threshold + 1):
        item_ngrams.add(tuple(item_words[i:i + threshold]))
    for start in range(len(text_words) - threshold + 1):
        window = tuple(text_words[start:start + threshold])
        if window in item_ngrams:
            return " ".join(window)
    return None


def copy_match(
    edits: Sequence[Mapping[str, Any]],
    parent_state: Mapping[str, Any],
    records: Sequence[Mapping[str, Any]],
    threshold: int = 8,
) -> list[str]:
    """Check proposal edits for verbatim copies of train-item inputs.

    Returns a list of ``E-copy`` refusal strings (empty = pass).
    Text already in the parent state is excluded: a child that inherits a
    copied span from its parent is not refused for it.
    """
    if threshold < 1:
        return []
    item_inputs = _item_input_texts(records)
    if not item_inputs:
        return []
    new_texts = _edit_texts(edits)
    if not new_texts:
        return []
    parent_ng = _parent_ngrams(parent_state, threshold)
    for text in new_texts:
        words = _normalise(text)
        if len(words) < threshold:
            continue
        for item_id, input_text in item_inputs:
            input_words = _normalise(input_text)
            matched = _has_consecutive_match(words, input_words, threshold)
            if matched and tuple(matched.split()) not in parent_ng:
                return [
                    f"{REFUSAL_CODE}: the edit copies {threshold}+ consecutive words "
                    f"from train item {item_id!r} input verbatim "
                    f"(\"{matched}\"); write a general rule, never embed an item's text"
                ]
    return []
