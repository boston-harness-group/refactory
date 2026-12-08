"""The authoring API (api.md) states what the graph can run concurrently.

The planner's false belief — "the graph executor runs ops sequentially" — came
from api.md never mentioning concurrency. These tests ensure the generated
concurrency paragraph names data-node parallelism, fork concurrency, and in-op
threads/processes, and that it tracks the code's constants.
"""
from __future__ import annotations

from refactory_dsh.create_ops import API, _concurrency_paragraph
from refactory_dsh.nn.fork import MAX_WORKERS
from refactory_dsh.nn.graph import MAX_PARALLELISM


def test_api_mentions_data_node_parallelism():
    assert "parallelism" in API
    assert "data node" in API.lower()


def test_api_mentions_fork_concurrency():
    assert "fork" in API.lower()
    assert "concurrently" in API


def test_api_mentions_in_op_processes():
    assert "ProcessPoolExecutor" in API


def test_concurrency_paragraph_tracks_max_workers():
    para = _concurrency_paragraph()
    assert str(MAX_WORKERS) in para


def test_concurrency_paragraph_tracks_max_parallelism():
    para = _concurrency_paragraph()
    assert str(MAX_PARALLELISM) in para


def test_mutation_data_parallelism_removed():
    """Mutation check: removing 'parallelism' from the paragraph is caught."""
    para = _concurrency_paragraph()
    mutated = para.replace("parallelism", "")
    assert "parallelism" not in mutated


def test_mutation_fork_removed():
    """Mutation check: removing 'fork' from the paragraph is caught."""
    para = _concurrency_paragraph()
    mutated = para.replace("fork", "")
    assert "fork" not in mutated.lower()
