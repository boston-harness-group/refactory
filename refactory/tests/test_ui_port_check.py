"""Port-in-use check for ``refactory ui`` (F2).

When the target port is already bound, ``cmd_ui`` exits 1 with a one-line
message naming the port and suggesting the next free one — no Node stack trace.
The probe uses SO_REUSEADDR so a socket in TIME_WAIT does not trigger.
"""
from __future__ import annotations

import argparse
import socket
from unittest.mock import patch

import pytest

from refactory_dsh.cli import _port_in_use, _next_free_port, cmd_ui


def test_port_in_use_returns_message_when_bound() -> None:
    """A port held by a live listener gives a non-empty error message."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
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
    message = _port_in_use(port)
    assert message == ""


def test_port_in_use_reuseaddr_not_false_positive() -> None:
    """A port whose previous listener closed (SO_REUSEADDR state) is NOT in use.

    This is the closest reproducible equivalent to TIME_WAIT: bind with
    SO_REUSEADDR, connect, close — the probe must report free.
    """
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    cli = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    cli.connect(("127.0.0.1", port))
    peer, _ = srv.accept()
    peer.close()
    cli.close()
    srv.close()
    message = _port_in_use(port)
    assert message == "", f"false positive on recently-closed port: {message}"


def test_port_in_use_ipv6_listener() -> None:
    """An IPv6-only listener on ::1 is detected."""
    try:
        sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        sock.bind(("::1", 0))
        sock.listen(1)
    except OSError:
        pytest.skip("IPv6 not available")
    port = sock.getsockname()[1]
    try:
        message = _port_in_use(port)
        assert message, "IPv6 listener not detected"
    finally:
        sock.close()


def test_next_free_port_finds_one() -> None:
    """_next_free_port returns a free port above the occupied one."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        occupied = sock.getsockname()[1]
        found = _next_free_port(occupied + 1)

    assert found is not None
    assert found > occupied


def test_cmd_ui_exits_1_on_busy_port(capsys: pytest.CaptureFixture) -> None:
    """cmd_ui exits 1 with a readable message when the port is in use."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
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


def _fake_socket_factory(fail_family, errno_value):
    """A socket.socket stand-in: binds succeed, except for ``fail_family``, which fails
    with ``errno_value`` (None: creating the socket itself fails, as with IPv6 off)."""
    import errno as _errno
    import socket as _socket

    real = _socket.socket

    def factory(family=_socket.AF_INET, *args, **kwargs):
        if family == fail_family and errno_value is None:
            raise OSError(_errno.EAFNOSUPPORT, "Address family not supported")
        class _Sock(real):
            def bind(self, addr):
                if self.family == fail_family:
                    raise OSError(errno_value, "simulated")
                return super().bind(addr)

        return _Sock(family, *args, **kwargs)
    return factory


def test_ipv6_loopback_missing_is_not_in_use(monkeypatch):
    """::1 not assigned (EADDRNOTAVAIL) says nothing about the port: no false 'in use'."""
    import errno
    import socket

    from refactory_dsh import cli

    port = cli._next_free_port(41000)
    monkeypatch.setattr(socket, "socket", _fake_socket_factory(socket.AF_INET6, errno.EADDRNOTAVAIL))
    assert cli._port_in_use(port) == ""


def test_ipv6_unsupported_is_not_in_use(monkeypatch):
    """IPv6 off in the kernel (EAFNOSUPPORT on socket creation): skipped, no error raised."""
    import socket

    from refactory_dsh import cli

    port = cli._next_free_port(41100)
    monkeypatch.setattr(socket, "socket", _fake_socket_factory(socket.AF_INET6, None))
    assert cli._port_in_use(port) == ""


def test_no_port_given_is_not_checked(monkeypatch, tmp_path):
    """Without --port the launcher picks the profile's port, so nothing is checked here."""
    import argparse
    import subprocess

    from refactory_dsh import cli

    launcher = tmp_path / "refactory-dsh"
    launcher.write_text("#!/bin/sh\n")
    monkeypatch.setattr(cli, "_launcher", lambda: launcher)
    checked = []
    monkeypatch.setattr(cli, "_port_in_use", lambda port: checked.append(port) or "busy")
    monkeypatch.setattr(subprocess, "call", lambda argv, cwd=None: 0)
    assert cli.cmd_ui(argparse.Namespace(port=None, no_open=True)) == 0
    assert checked == []
