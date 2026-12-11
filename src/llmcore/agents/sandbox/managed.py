"""Opt-in managed execution contracts for sandbox providers."""

from dataclasses import dataclass
from typing import Literal, Protocol

Stream = Literal["stdout", "stderr"]
ProcessState = Literal["created", "running", "exited", "cancelled", "timed_out", "failed", "unknown", "lost"]


class ManagedExecutionError(ValueError):
    """The managed operation cannot be completed."""


class ManagedUnavailable(ManagedExecutionError):
    """The original execution target is unavailable."""


class ManagedStartUnknown(ManagedExecutionError):
    """A start may have reached the backend. Inspect the original operation key."""


class ManagedConflict(ManagedExecutionError):
    """An operation key or environment binding changed."""


@dataclass(frozen=True, slots=True)
class DockerSSHBinding:
    host: str
    port: int
    user: str
    socket_path: str
    known_hosts_sha256: str


@dataclass(frozen=True, slots=True)
class ManagedEnvironment:
    id: str
    revision: str
    backend: str
    workspace_root: str
    path_semantics: str = "posix"
    argv: bool = True
    shell: bool = False
    stdin: bool = False
    pty: bool = False
    separate_streams: bool = True
    network: str = "unknown"
    filesystem: str = "unknown"
    process_tree_cancel: str = "unknown"
    reconnect: str = "unsupported"
    environment_allowlist: tuple[str, ...] = ()
    output_retention: str = "unknown"
    image_id: str | None = None
    snapshot_root: str | None = None
    artifact_root: str | None = None
    ssh: DockerSSHBinding | None = None


@dataclass(frozen=True, slots=True)
class WorkspaceInput:
    """Identity of the exact bounded workspace archive required by a job."""

    sha256: str
    byte_count: int
    revision: str | None = None


@dataclass(frozen=True, slots=True)
class ProcessRequest:
    operation_key: str
    environment_revision: str
    argv: tuple[str, ...]
    cwd: str = "."
    timeout_seconds: int = 60
    output_limit: int = 512 * 1024
    environment: tuple[tuple[str, str], ...] = ()
    pty: bool = False
    workspace: WorkspaceInput | None = None
    artifacts: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ProcessHandle:
    environment_id: str
    environment_revision: str
    operation_key: str
    generation: str


@dataclass(frozen=True, slots=True)
class ProcessStatus:
    handle: ProcessHandle
    state: ProcessState
    returncode: int | None = None
    detail: str | None = None
    workspace: WorkspaceInput | None = None


@dataclass(frozen=True, slots=True)
class OperationListing:
    handle: ProcessHandle
    backend_state: str


@dataclass(frozen=True, slots=True)
class OperationPage:
    operations: tuple[OperationListing, ...]
    next_before: ProcessHandle | None = None


class ManagedInventory(Protocol):
    """Optional bounded discovery within a bound execution environment."""

    async def list_operations(self, limit: int = 16, *, before: ProcessHandle | None = None) -> OperationPage: ...


@dataclass(frozen=True, slots=True)
class OutputPage:
    stream: Stream
    offset: int
    next_offset: int
    available_bytes: int
    data: bytes
    eof: bool
    dropped_bytes: int | None


@dataclass(frozen=True, slots=True)
class ArtifactReceipt:
    path: str
    state: Literal["ready", "missing", "unsafe_or_changed", "too_large", "unavailable"]
    byte_count: int | None = None
    sha256: str | None = None


@dataclass(frozen=True, slots=True)
class ArtifactContent:
    receipt: ArtifactReceipt
    data: bytes


class ManagedArtifacts(Protocol):
    """Optional retained files declared as part of a managed request."""

    async def list_artifacts(self, handle: ProcessHandle) -> tuple[ArtifactReceipt, ...]: ...
    async def read_artifact(self, handle: ProcessHandle, path: str) -> ArtifactContent: ...


class ManagedExecution(Protocol):
    """Optional companion to the existing whole-result sandbox interface."""

    def describe_environment(self) -> ManagedEnvironment: ...
    def request_fingerprint(self, request: ProcessRequest) -> str: ...
    async def start_process(self, request: ProcessRequest, *, archive: bytes | None = None) -> ProcessHandle: ...
    async def lookup_start(self, request: ProcessRequest) -> ProcessHandle | None: ...
    async def lookup_operation(self, operation_key: str) -> ProcessStatus | None: ...
    async def read_output(self, handle: ProcessHandle, stream: Stream, offset: int, limit: int) -> OutputPage: ...
    async def wait_process(self, handle: ProcessHandle, wait_seconds: float = 0) -> ProcessStatus: ...
    async def cancel_process(self, handle: ProcessHandle) -> Literal["accepted", "finished", "unknown"]: ...
