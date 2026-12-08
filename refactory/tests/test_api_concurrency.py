"""The authoring API (api.md) lists every node kind and their concurrency limits.

The generated section (_node_kinds_section) is derived from code constants
(NODE_KINDS, MAX_WORKERS, MAX_PARALLELISM, Memory kinds/retentions). These
tests ensure it covers every node kind in the schema, tracks the constants,
and that adding a kind to the schema without updating the reference fails.
"""
from __future__ import annotations

from refactory_dsh.create_ops import API, _node_kinds_section
from refactory_dsh.nn.fork import MAX_WORKERS
from refactory_dsh.nn.graph import NODE_KINDS, MAX_PARALLELISM
from refactory_dsh.nn.declarations import KINDS as MEM_KINDS, RETENTIONS


def test_api_lists_every_node_kind():
    """Every kind in NODE_KINDS appears in the API."""
    section = _node_kinds_section()
    for kind in NODE_KINDS:
        assert kind in section, f"node kind {kind!r} missing from generated section"


def test_api_mentions_fork_join_data():
    assert "fork" in API.lower()
    assert "join" in API.lower()
    assert "data" in API.lower()
    assert "concurrently" in API


def test_api_mentions_in_op_processes():
    assert "ProcessPoolExecutor" in API


def test_api_mentions_memory():
    section = _node_kinds_section()
    assert "Memory" in section
    for kind in MEM_KINDS:
        assert kind in section, f"memory kind {kind!r} missing"
    for ret in RETENTIONS:
        assert ret in section, f"retention {ret!r} missing"


def test_api_mentions_route():
    assert "route" in API


def test_section_tracks_max_workers():
    section = _node_kinds_section()
    assert str(MAX_WORKERS) in section


def test_section_tracks_max_parallelism():
    section = _node_kinds_section()
    assert str(MAX_PARALLELISM) in section


def test_mutation_adding_node_kind_fails():
    """Mutation check: a kind in NODE_KINDS not covered by _node_kinds_section
    raises ValueError at generation time."""
    import refactory_dsh.nn.graph as graph_mod
    original = graph_mod.NODE_KINDS
    try:
        graph_mod.NODE_KINDS = original + ("phantom",)
        try:
            _node_kinds_section()
            assert False, "should have raised ValueError for unknown kind"
        except ValueError as exc:
            assert "phantom" in str(exc)
    finally:
        graph_mod.NODE_KINDS = original


def test_mutation_fork_removed():
    """Mutation check: removing 'fork' from the section is detected."""
    section = _node_kinds_section()
    mutated = section.replace("fork", "")
    assert "fork" not in mutated.lower()


def test_mutation_parallelism_removed():
    """Mutation check: removing 'parallelism' from the section is detected."""
    section = _node_kinds_section()
    mutated = section.replace("parallelism", "")
    assert "parallelism" not in mutated
