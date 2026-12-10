"""README "Optimize your own task": `task from` writes a [meta] table and `task check`
reads the card it wrote without a Python warning on the terminal."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from refactory_dsh.task_from import cli_main as task_from
from refactory_dsh.task_check import cli_main as task_check
from refactory_dsh.tasks import load_card

README_ROWS = [
    {"qid": "q1", "question": "What is 7 * 8?", "answer": "56"},
    {"qid": "q2", "question": "What is the capital of France?", "answer": "Paris"},
    {"qid": "q3", "question": "How many sides does a hexagon have?", "answer": "6"},
    {"qid": "q4", "question": "What is 15% of 200?", "answer": "30"},
    {"qid": "q5", "question": "Which planet is closest to the Sun?", "answer": "Mercury"},
]


def _card(tmp_path: Path, monkeypatch, capsys) -> Path:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "questions.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in README_ROWS))
    assert task_from(["data/questions.jsonl", "--out", "my_task.toml"]) == 0
    written = capsys.readouterr()
    assert "Warning" not in written.err and "warnings.warn" not in written.err, written.err
    assert "[meta]" in (tmp_path / "my_task.toml").read_text()
    return tmp_path / "my_task.toml"


def test_task_check_on_the_readme_card_prints_no_warning(tmp_path, monkeypatch, capsys):
    card = _card(tmp_path, monkeypatch, capsys)
    assert task_check([str(card)]) == 0
    said = capsys.readouterr()
    assert said.err == "", said.err
    assert said.out.count("PASS ") == 4 and said.out.count("SKIP ") == 2, said.out


def test_meta_is_read_onto_the_task(tmp_path, monkeypatch, capsys):
    card = _card(tmp_path, monkeypatch, capsys)
    assert load_card(card).meta == {"source": "data/questions.jsonl", "license": "unknown"}


def test_any_other_warning_is_one_plain_line(tmp_path, monkeypatch, capsys):
    card = _card(tmp_path, monkeypatch, capsys)
    card.write_text('favourite_colour = "blue"\n' + card.read_text())
    assert task_check([str(card)]) == 0
    err = capsys.readouterr().err
    assert err == f"refactory: warning: {card}: unknown task-card key 'favourite_colour'\n"


def test_meta_that_is_not_a_table_is_refused_plainly(tmp_path, monkeypatch, capsys):
    card = _card(tmp_path, monkeypatch, capsys)
    card.write_text(card.read_text().replace("[meta]\n", "").replace(
        'source = "data/questions.jsonl"\nlicense = "unknown"\n', "") + "")
    text = card.read_text().replace('scorer = "answer_match"', 'scorer = "answer_match"\nmeta = "x"')
    card.write_text(text)
    assert task_check([str(card)]) == 2
    assert "refactory: " in capsys.readouterr().err
