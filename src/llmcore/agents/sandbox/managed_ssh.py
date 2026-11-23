"""Host-key-verified Unix socket forwarding for a managed Docker engine."""

import asyncio
import hashlib
import ipaddress
import os
import re
import shutil
import signal
import stat
import sys
from collections.abc import Mapping
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from .managed import DockerSSHBinding, ManagedExecutionError, ManagedUnavailable

_HOST = re.compile(r"[a-z0-9][a-z0-9.-]{0,252}", re.IGNORECASE | re.ASCII)
_USER = re.compile(r"[a-z_][a-z0-9_.-]{0,63}", re.IGNORECASE | re.ASCII)
_SOCKET = re.compile(r"/[a-zA-Z0-9/_.-]{1,106}")
_MAX_HOST_KEYS = 128 * 1024


@dataclass(frozen=True, slots=True)
class DockerSSHConfig:
    host: str
    user: str
    known_hosts: str
    identity_file: str
    port: int = 22
    socket_path: str = "/var/run/docker.sock"

    @classmethod
    def from_config(cls, config: Mapping) -> "DockerSSHConfig":
        if not isinstance(config, Mapping):
            raise ManagedExecutionError("Use a managed SSH configuration table")
        try:
            return cls(**config)
        except TypeError as exc:
            raise ManagedExecutionError("Set SSH host, user, known_hosts and identity_file, with optional port and socket_path") from exc

    def _binding(self, keys: bytes) -> DockerSSHBinding:
        if not isinstance(self.host, str) or not _HOST.fullmatch(self.host):
            try:
                if not isinstance(self.host, str) or "%" in self.host:
                    raise ValueError
                ipaddress.IPv6Address(self.host)
            except ValueError as exc:
                raise ManagedExecutionError("Use an explicit SSH hostname or IP address") from exc
        if (type(self.port) is not int or not 1 <= self.port <= 65535
                or not isinstance(self.user, str) or not _USER.fullmatch(self.user)):
            raise ManagedExecutionError("Use an explicit SSH user and a valid port")
        if (not isinstance(self.socket_path, str) or not _SOCKET.fullmatch(self.socket_path)
                or str(PurePosixPath(self.socket_path)) != self.socket_path or ".." in PurePosixPath(self.socket_path).parts):
            raise ManagedExecutionError("Use a canonical absolute remote Docker socket path")
        return DockerSSHBinding(self.host.lower(), self.port, self.user, self.socket_path, hashlib.sha256(keys).hexdigest())


def _local_reference(value, label):
    if not isinstance(value, str) or not value.isprintable() or any(char in value for char in ("%", "$")):
        raise ManagedExecutionError(f"Use an absolute local {label} file reference")
    try:
        path = Path(value).expanduser()
        if not path.is_absolute():
            raise ValueError
        path = path.resolve(strict=True)
        if not path.is_file() or any(char in str(path) for char in ("%", "$", "\n", "\r")):
            raise ValueError
    except (ValueError, RuntimeError, OSError) as exc:
        raise ManagedExecutionError(f"Use an accessible absolute local {label} file reference") from exc
    return path


def _references(config):
    keys = _local_reference(config.known_hosts, "known_hosts")
    identity = _local_reference(config.identity_file, "SSH identity")
    try:
        with os.fdopen(os.open(keys, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                raise OSError
            data = stream.read(_MAX_HOST_KEYS + 1)
        if not data.strip() or len(data) > _MAX_HOST_KEYS:
            raise OSError
    except OSError as exc:
        raise ManagedExecutionError("Use a nonempty, readable known_hosts file up to 128 KiB") from exc
    return config._binding(data), data, identity


async def _diagnostic(stderr):
    tail = b""
    while chunk := await stderr.read(4096):
        tail = (tail + chunk)[-8192:]
    tail = tail.lower()
    if b"host key verification failed" in tail:
        return "SSH host key verification failed for the managed Docker target"
    if b"permission denied" in tail:
        return "SSH public-key authentication failed for the managed Docker target"
    return "Could not open SSH forwarding to the managed Docker target"


async def _release(process, stderr):
    process.stdin.close()
    try:
        await asyncio.wait_for(process.wait(), timeout=2)
    except TimeoutError:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        await process.wait()
    await stderr


@asynccontextmanager
async def forward_docker_socket(config: DockerSSHConfig):
    if os.name != "posix" or not (ssh := shutil.which("ssh")):
        raise ManagedUnavailable("Managed Docker over SSH requires the OpenSSH client on POSIX")
    binding, keys, identity = await asyncio.to_thread(_references, config)
    with TemporaryDirectory(prefix="llmcore-ssh-", dir="/tmp") as directory:
        path = Path(directory)
        socket = path / "docker.sock"
        keys_file = path / "known_hosts"
        await asyncio.to_thread(keys_file.write_bytes, keys)
        command = [
            ssh, "-F", "/dev/null", "-N", "-T", "-p", str(binding.port), "-l", binding.user,
            "-i", str(identity), "-o", "BatchMode=yes", "-o", "PreferredAuthentications=publickey",
            "-o", "IdentitiesOnly=yes", "-o", "IdentityAgent=none", "-o", "ForwardAgent=no",
            "-o", "StrictHostKeyChecking=yes", "-o", "GlobalKnownHostsFile=/dev/null",
            "-o", f"UserKnownHostsFile={keys_file}", "-o", "UpdateHostKeys=no", "-o", "VerifyHostKeyDNS=no",
            "-o", "ExitOnForwardFailure=yes", "-o", "ConnectTimeout=5", "-o", "ConnectionAttempts=1",
            "-L", f"{socket}:{binding.socket_path}", "--", binding.host,
        ]
        guard = Path(__file__).with_name("_ssh_forward_guard.py")
        try:
            process = await asyncio.create_subprocess_exec(
                sys.executable, "-I", str(guard), directory, *command,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
                start_new_session=True, env={**os.environ, "LC_ALL": "C"},
            )
        except OSError as exc:
            raise ManagedUnavailable("Could not start OpenSSH forwarding for the managed Docker target") from exc
        stderr = asyncio.create_task(_diagnostic(process.stderr))
        try:
            try:
                async with asyncio.timeout(8):
                    while not socket.is_socket():
                        if process.returncode is not None:
                            raise ManagedUnavailable(await stderr)
                        await asyncio.sleep(0.02)
            except TimeoutError as exc:
                raise ManagedUnavailable("Timed out opening SSH forwarding to the managed Docker target") from exc
            yield str(socket), binding
        finally:
            await _release(process, stderr)
