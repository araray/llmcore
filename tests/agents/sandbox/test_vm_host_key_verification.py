# tests/agents/sandbox/test_vm_host_key_verification.py
"""The VM sandbox connects only to a machine whose SSH host key is known.

The provider used to accept any host key on first sight. The sandbox sends the
agent's code and files to that machine, so whoever answered on the configured
address received them. These tests use the real paramiko against an SSH server
that runs inside the test, on the loopback interface: they check that an
unknown key and a changed key are refused before the client authenticates, and
that a recorded key is accepted.

``HOME`` points at a temporary directory, so the known_hosts file and the keys
of the person running the tests are never read.
"""

from __future__ import annotations

import socket
import threading

import pytest

paramiko = pytest.importorskip("paramiko")

from llmcore.agents.sandbox.base import SandboxConfig  # noqa: E402
from llmcore.agents.sandbox.exceptions import (  # noqa: E402
    SandboxConnectionError,
    SandboxError,
    SandboxInitializationError,
)
from llmcore.agents.sandbox.vm_provider import VMSandboxProvider  # noqa: E402


class _Server(paramiko.ServerInterface):
    """Accepts any public key and records that the client got as far as asking."""

    def __init__(self) -> None:
        self.authentication_attempted = threading.Event()

    def get_allowed_auths(self, username: str) -> str:
        return "publickey"

    def check_auth_publickey(self, username: str, key) -> int:
        self.authentication_attempted.set()
        return paramiko.AUTH_SUCCESSFUL


class _SshServer:
    """One SSH connection on a loopback port, presenting ``host_key``."""

    def __init__(self, host_key) -> None:
        self.host_key = host_key
        self.interface = _Server()
        self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._listener.bind(("127.0.0.1", 0))
        self._listener.listen(1)
        self._listener.settimeout(10)
        self.port = self._listener.getsockname()[1]
        self._transport = None
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self) -> None:
        try:
            connection, _ = self._listener.accept()
        except OSError:
            return
        self._transport = paramiko.Transport(connection)
        self._transport.add_server_key(self.host_key)
        try:
            self._transport.start_server(server=self.interface)
        except (paramiko.SSHException, EOFError, OSError):
            # The client hung up, which is what a refused host key looks like
            # from this side.
            return

    def close(self) -> None:
        self._listener.close()
        self._thread.join(timeout=10)
        if self._transport is not None:
            self._transport.close()


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A home directory with no SSH files of its own."""
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".ssh").mkdir(mode=0o700)
    return tmp_path


@pytest.fixture
def client_key_file(home):
    key_file = home / "client_key"
    paramiko.ECDSAKey.generate().write_private_key_file(str(key_file))
    return key_file


@pytest.fixture
def server():
    ssh_server = _SshServer(paramiko.ECDSAKey.generate())
    yield ssh_server
    ssh_server.close()


def _known_hosts_file(directory, port: int, key):
    """Write a known_hosts file that records ``key`` for the test server."""
    known_hosts = paramiko.HostKeys()
    known_hosts.add(f"[127.0.0.1]:{port}", key.get_name(), key)
    known_hosts_file = directory / "vm_known_hosts"
    known_hosts.save(str(known_hosts_file))
    return known_hosts_file


def _provider(server: _SshServer, client_key_file, **kwargs) -> VMSandboxProvider:
    return VMSandboxProvider(
        host="127.0.0.1",
        port=server.port,
        username="agent",
        private_key_path=str(client_key_file),
        use_ssh_agent=False,
        connection_timeout=10,
        **kwargs,
    )


def _assert_stopped_after_the_host_key_check(error: SandboxError, server: _SshServer) -> None:
    """The client accepted the host key and went on to log in."""
    assert server.interface.authentication_attempted.is_set()
    assert "known_hosts" not in str(error)
    assert "does not match" not in str(error)


@pytest.mark.asyncio
async def test_a_host_with_an_unrecorded_key_is_refused(server, client_key_file):
    provider = _provider(server, client_key_file)

    with pytest.raises(SandboxConnectionError) as refused:
        await provider.initialize(SandboxConfig())

    message = str(refused.value)
    assert "not found in known_hosts" in message
    # The error tells the operator what to do next, with their host and port.
    assert f"ssh-keyscan -p {server.port} 127.0.0.1" in message
    assert "agents.sandbox.vm.known_hosts_path" in message
    # Refused before authentication: the server never saw the client's key.
    assert not server.interface.authentication_attempted.is_set()


@pytest.mark.asyncio
async def test_a_host_whose_key_differs_from_the_recorded_one_is_refused(
    server, client_key_file, home
):
    another_key = paramiko.ECDSAKey.generate()
    known_hosts_file = _known_hosts_file(home, server.port, another_key)
    provider = _provider(server, client_key_file, known_hosts_path=str(known_hosts_file))

    with pytest.raises(SandboxConnectionError, match="does not match"):
        await provider.initialize(SandboxConfig())

    assert not server.interface.authentication_attempted.is_set()


@pytest.mark.asyncio
async def test_a_host_recorded_in_known_hosts_path_is_accepted(server, client_key_file, home):
    known_hosts_file = _known_hosts_file(home, server.port, server.host_key)
    provider = _provider(server, client_key_file, known_hosts_path=str(known_hosts_file))

    # The test server accepts the login and nothing after it (no SFTP), so
    # initialisation still fails, but past the host key check.
    with pytest.raises(SandboxError) as stopped:
        await provider.initialize(SandboxConfig())

    _assert_stopped_after_the_host_key_check(stopped.value, server)


@pytest.mark.asyncio
async def test_a_host_recorded_in_the_users_known_hosts_is_accepted(server, client_key_file, home):
    known_hosts_file = _known_hosts_file(home, server.port, server.host_key)
    known_hosts_file.rename(home / ".ssh" / "known_hosts")
    provider = _provider(server, client_key_file)

    with pytest.raises(SandboxError) as stopped:
        await provider.initialize(SandboxConfig())

    _assert_stopped_after_the_host_key_check(stopped.value, server)


@pytest.mark.asyncio
async def test_a_known_hosts_path_that_cannot_be_read_stops_before_connecting(
    server, client_key_file, home
):
    missing = home / "no_such_known_hosts"
    provider = _provider(server, client_key_file, known_hosts_path=str(missing))

    with pytest.raises(SandboxInitializationError, match="Could not read known_hosts file"):
        await provider.initialize(SandboxConfig())

    assert not server.interface.authentication_attempted.is_set()
