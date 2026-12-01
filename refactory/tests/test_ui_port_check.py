"""Port-in-use check for ``refactory ui`` (F2).

When the target port is already bound, ``cmd_ui`` exits 1 with a one-line
message naming the port and suggesting the next free one — no Node stack trace.
"""
from __future__ import annotations

import argparse
import socket
from unittest.mock import patch

import pytest

from refactory_dsh.cli import _port_in_use, _next_free_port, cmd_ui


def test_port_in_use_returns_message_when_bound() -> None:
    """A port held by a socket gives a non-empty error message."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        message = _port_in_use(port)

    assert message
    assert str(port) in message
    assert "--port" in message


def test_port_in_use_returns_empty_when_free() -> None:
    """A free port gives no error."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    # Port is now free (socket closed)
    message = _port_in_use(port)
    assert message == ""


def test_next_free_port_finds_one() -> None:
    """_next_free_port returns a free port above the occupied one."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        occupied = sock.getsockname()[1]
        found = _next_free_port(occupied + 1)

    assert found is not None
    assert found > occupied


def test_cmd_ui_exits_1_on_busy_port(capsys: pytest.CaptureFixture) -> None:
    """cmd_ui exits 1 with a readable message when the port is in use."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        args = argparse.Namespace(port=port, no_open=False)
        with patch("refactory_dsh.cli._launcher") as mock_launcher:
            mock_launcher.return_value.exists.return_value = True
            code = cmd_ui(args)

    assert code == 1
    captured = capsys.readouterr()
    assert str(port) in captured.err
    assert "in use" in captured.err
    assert "--port" in captured.err


def test_cmd_ui_no_stack_trace_on_busy_port(capsys: pytest.CaptureFixture) -> None:
    """The error message is a single clean line, not a traceback."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        args = argparse.Namespace(port=port, no_open=False)
        with patch("refactory_dsh.cli._launcher") as mock_launcher:
            mock_launcher.return_value.exists.return_value = True
            code = cmd_ui(args)

    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    assert "EADDRINUSE" not in captured.err
    lines = [line for line in captured.err.strip().splitlines() if line.strip()]
    assert len(lines) == 1
