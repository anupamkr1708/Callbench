"""Runtime must not touch the network. Any socket use during a full demo fails the test."""

from __future__ import annotations

import socket

import pytest

from callbench.cli import main
from tests.conftest import DATASET, POLICY


def test_demo_core_runs_with_all_network_access_forbidden(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("network access attempted during runtime")

    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    code = main(
        ["demo-core", "--home", str(tmp_path), "--dataset", str(DATASET), "--policy", str(POLICY)]
    )
    assert code == 0


@pytest.mark.parametrize("module", ["requests", "httpx", "urllib3", "aiohttp"])
def test_no_http_client_libraries_are_dependencies(module):
    import importlib.util
    from pathlib import Path

    import callbench

    src = Path(callbench.__file__).resolve().parent
    for path in src.rglob("*.py"):
        assert f"import {module}" not in path.read_text(), f"{path} imports {module}"
    assert importlib.util is not None
