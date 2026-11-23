"""Reconnectable Docker jobs with one network-disabled container per operation."""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import math
import re
import tarfile
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path, PurePosixPath
from typing import Literal

from ._docker_job_runner import (
    ARTIFACT_ENV,
    ARTIFACT_ROOT,
    MAX_ARTIFACT_BYTES,
    MAX_ARTIFACTS,
    MAX_WORKSPACE_ARCHIVE,
    SNAPSHOT_ROOT,
    workspace_archive_name,
    workspace_path,
)
from .managed import (
    ArtifactContent,
    ArtifactReceipt,
    DockerSSHBinding,
    ManagedConflict,
    ManagedEnvironment,
    ManagedExecutionError,
    ManagedStartUnknown,
    ManagedUnavailable,
    OperationListing,
    OperationPage,
    OutputPage,
    ProcessHandle,
    ProcessRequest,
    ProcessStatus,
    Stream,
    WorkspaceInput,
)

_PREFIX = "llmcore.managed."
_OPERATION = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_VERSION = "1"
_STREAMS = ("stdout", "stderr")
_TERMINAL = {"exited", "failed", "cancelled", "timed_out"}
_MAX_OUTPUT = 512 * 1024
_MAX_PAGE = 32 * 1024
_SHA256 = re.compile(r"[a-f0-9]{64}")
_UNAVAILABLE_ARTIFACTS = {"missing", "unsafe_or_changed", "too_large", "unavailable"}


def _json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _digest(value) -> str:
    return hashlib.sha256(_json(value).encode("ascii")).hexdigest()


def _artifact_paths(paths) -> tuple[str, ...]:
    if not isinstance(paths, (list, tuple)) or len(paths) > MAX_ARTIFACTS:
        raise ManagedExecutionError(f"Declare up to {MAX_ARTIFACTS} managed artifact paths")
    try:
        names = tuple(workspace_path(path) for path in paths)
    except (ValueError, UnicodeError) as exc:
        raise ManagedExecutionError("Use relative managed artifact paths inside the output directory") from exc
    if len(set(names)) != len(names):
        raise ManagedExecutionError("Managed artifact paths must be distinct")
    return names


def _artifact_receipt(path, row) -> ArtifactReceipt:
    if isinstance(row, dict):
        state = row.get("state")
        if state == "ready" and set(row) == {"state", "byte_count", "sha256"}:
            size, digest = row["byte_count"], row["sha256"]
            if type(size) is int and 0 <= size <= MAX_ARTIFACT_BYTES and isinstance(digest, str) and _SHA256.fullmatch(digest):
                return ArtifactReceipt(path, state, size, digest)
        if set(row) == {"state"} and isinstance(state, str) and state in _UNAVAILABLE_ARTIFACTS:
            return ArtifactReceipt(path, state)
    raise ManagedExecutionError("Docker job contains an invalid artifact receipt")


class DockerManagedExecution:
    """Target a locally available image and retain receipts until explicit removal."""

    def __init__(
        self, client, *, image: str, scope: str, root: str = "/tmp",
        environment_allowlist: tuple[str, ...] = (), _ssh_binding: DockerSSHBinding | None = None,
    ):
        from docker.errors import DockerException, NotFound
        from requests.exceptions import RequestException

        self._client = client
        self._docker_error = DockerException, RequestException
        self._not_found = NotFound
        if not isinstance(root, str) or "\0" in root:
            raise ManagedExecutionError("Provide an absolute container workspace root")
        root_path = PurePosixPath(root)
        if not scope or root_path.anchor != "/" or ".." in root_path.parts:
            raise ManagedExecutionError("Provide an execution scope and an absolute container workspace root")
        if any(not _ENV_NAME.fullmatch(name) for name in environment_allowlist):
            raise ManagedExecutionError("Invalid job environment allowlist")
        root = str(root_path)
        allowlist = tuple(sorted(set(environment_allowlist)))
        try:
            info = client.info()
            selected = client.images.get(image)
        except self._docker_error as exc:
            raise ManagedUnavailable("The managed Docker target or selected image is unavailable") from exc
        if info.get("OSType") != "linux" or not info.get("ID") or not selected.id:
            raise ManagedUnavailable("Managed jobs require an identified Linux Docker engine and image")
        # Docker image VOLUME instructions create writable mounts. This profile
        # promises that the child has only its isolated writable container layer.
        if selected.attrs.get("Config", {}).get("Volumes"):
            raise ManagedExecutionError("Use a managed image with no declared volumes")
        self._image_id = selected.id
        binding = ["docker", info["ID"], scope]
        if _ssh_binding is not None:
            binding.append(asdict(_ssh_binding))
        identity = _digest(binding)
        revision = _digest([_VERSION, identity, self._image_id, root, allowlist])
        self._environment = ManagedEnvironment(
            id=identity, revision=revision, backend="docker", workspace_root=root,
            network="disabled", filesystem="isolated_container", process_tree_cancel="container_exit",
            reconnect="docker_container", environment_allowlist=allowlist,
            output_retention="bounded_prefix_until_remove", image_id=self._image_id,
            snapshot_root=SNAPSHOT_ROOT, artifact_root=ARTIFACT_ROOT, ssh=_ssh_binding,
        )

    @classmethod
    def connect(cls, *, socket_path: str = "/var/run/docker.sock", **settings):
        try:
            import docker
        except ImportError as exc:
            raise ManagedUnavailable("Install llmcore with the Docker sandbox extra") from exc
        if not isinstance(socket_path, str) or "\0" in socket_path or not Path(socket_path).is_absolute():
            raise ManagedExecutionError("Use an absolute local Docker socket path")
        try:
            client = docker.DockerClient(base_url=f"unix://{socket_path}", timeout=5)
        except docker.errors.DockerException as exc:
            if settings.get("_ssh_binding") is not None:
                raise ManagedUnavailable("The Docker socket on the managed SSH target is unavailable") from exc
            raise ManagedUnavailable("The local Docker socket is unavailable") from exc
        try:
            return cls(client, **settings)
        except BaseException:
            client.close()
            raise

    @classmethod
    @asynccontextmanager
    async def connect_ssh(cls, *, target, **settings):
        from .managed_ssh import forward_docker_socket

        async with forward_docker_socket(target) as (socket, binding):
            opened = asyncio.create_task(asyncio.to_thread(cls.connect, socket_path=socket, _ssh_binding=binding, **settings))
            try:
                backend = await asyncio.shield(opened)
            except asyncio.CancelledError:
                result, = await asyncio.gather(opened, return_exceptions=True)
                if isinstance(result, cls):
                    await result.close()
                raise
            try:
                yield backend
            finally:
                await backend.close()

    async def close(self) -> None:
        await asyncio.to_thread(self._client.close)

    def describe_environment(self) -> ManagedEnvironment:
        return self._environment

    def _name(self, operation_key: str) -> str:
        if not isinstance(operation_key, str) or not _OPERATION.fullmatch(operation_key):
            raise ManagedExecutionError("Use a 1 to 128 character operation key")
        # The name excludes the revision so stale settings cannot start a new job
        # under an existing key after the workspace or image changes.
        return "llmcore-job-" + _digest([self._environment.id, operation_key])[:44]

    def _payload(self, request: ProcessRequest) -> dict:
        env = self._environment
        if request.environment_revision != env.revision:
            raise ManagedConflict("Execution environment revision changed")
        if request.pty:
            raise ManagedExecutionError("This Docker profile uses separate pipes with closed stdin")
        argv = request.argv
        if (not isinstance(argv, (list, tuple)) or not argv or len(argv) > 128 or not argv[0]
                or any(not isinstance(value, str) or "\0" in value for value in argv)):
            raise ManagedExecutionError("Supply a nonempty executable and argument array")
        if not isinstance(request.cwd, str) or not request.cwd or "\0" in request.cwd:
            raise ManagedExecutionError("Use a working directory relative to the image workspace root")
        cwd = PurePosixPath(request.cwd)
        if cwd.is_absolute() or ".." in cwd.parts:
            raise ManagedExecutionError("Use a working directory relative to the image workspace root")
        if type(request.timeout_seconds) is not int or not 1 <= request.timeout_seconds <= 86400:
            raise ManagedExecutionError("Use a timeout from 1 through 86400 seconds")
        if type(request.output_limit) is not int or not 1 <= request.output_limit <= _MAX_OUTPUT:
            raise ManagedExecutionError(f"Retain 1 through {_MAX_OUTPUT} bytes per output stream")
        variables = dict(request.environment)
        if len(variables) != len(request.environment) or any(
            key not in env.environment_allowlist or not isinstance(value, str) or "\0" in value
            for key, value in variables.items()
        ):
            raise ManagedExecutionError("Requested variables exceed the managed environment allowlist")
        payload = {
            "root": env.workspace_root, "cwd": str(cwd), "argv": argv,
            "environment": sorted(variables.items()), "timeout_seconds": request.timeout_seconds,
            "output_limit": request.output_limit,
        }
        if (workspace := request.workspace) is not None:
            if (
                not isinstance(workspace, WorkspaceInput)
                or not isinstance(workspace.sha256, str) or not re.fullmatch(r"[a-f0-9]{64}", workspace.sha256)
                or type(workspace.byte_count) is not int or not 1 <= workspace.byte_count <= MAX_WORKSPACE_ARCHIVE
                or (workspace.revision is not None and (
                    not isinstance(workspace.revision, str) or not workspace.revision.isprintable()
                    or len(workspace.revision) > 128
                ))
            ):
                raise ManagedExecutionError("Invalid managed workspace archive identity")
            payload.update(root=SNAPSHOT_ROOT, workspace=asdict(workspace))
        if artifacts := _artifact_paths(request.artifacts):
            if ARTIFACT_ENV in variables:
                raise ManagedExecutionError(f"{ARTIFACT_ENV} is reserved for managed artifact collection")
            payload["artifacts"] = artifacts
        if len(_json(payload)) > 16384:
            raise ManagedExecutionError("Job arguments and environment exceed 16 KiB")
        return payload

    def _lookup(self, operation_key: str, *, generation: str | None = None):
        try:
            container = self._client.containers.get(generation or self._name(operation_key))
        except self._not_found:
            return None
        except self._docker_error as exc:
            raise ManagedUnavailable("Could not inspect the original Docker operation") from exc
        labels = container.labels
        if (
            labels.get(_PREFIX + "version") != _VERSION
            or labels.get(_PREFIX + "environment") != self._environment.id
            or labels.get(_PREFIX + "operation") != operation_key
        ):
            raise ManagedConflict("Docker object does not match the requested managed job")
        if labels.get(_PREFIX + "revision") != self._environment.revision:
            raise ManagedConflict("The job belongs to a different environment revision")
        if generation is not None and container.id != generation:
            raise ManagedConflict("The job generation changed")
        return container

    def _handle(self, operation_key: str, container) -> ProcessHandle:
        env = self._environment
        return ProcessHandle(env.id, env.revision, operation_key, container.id)

    def _bound(self, handle: ProcessHandle):
        env = self._environment
        if handle.environment_id != env.id or handle.environment_revision != env.revision:
            raise ManagedConflict("The job handle belongs to a different execution target")
        self._name(handle.operation_key)
        if not re.fullmatch(r"[a-f0-9]{64}", handle.generation):
            raise ManagedExecutionError("Invalid Docker job generation")
        return self._lookup(handle.operation_key, generation=handle.generation)

    def _adopt(self, container, key, digest):
        if container.labels.get(_PREFIX + "request") != digest:
            raise ManagedConflict("The operation key already refers to a different request")
        if container.status == "created":
            raise ManagedStartUnknown("The operation was reserved and start has not been confirmed")
        return self._handle(key, container)

    def request_fingerprint(self, request: ProcessRequest) -> str:
        self._name(request.operation_key)
        return _digest(self._payload(request))

    async def lookup_start(self, request: ProcessRequest) -> ProcessHandle | None:
        """Verify an exact prior admission without issuing a launch."""
        digest = self.request_fingerprint(request)
        key = request.operation_key
        container = await asyncio.to_thread(self._lookup, key)
        return self._adopt(container, key, digest) if container is not None else None

    def _start(self, request: ProcessRequest, archive: bytes | None) -> ProcessHandle:
        key = request.operation_key
        name = self._name(key)
        payload = self._payload(request)
        digest = _digest(payload)
        workspace = request.workspace
        if archive is not None and (
            not isinstance(archive, bytes) or workspace is None or len(archive) != workspace.byte_count
            or hashlib.sha256(archive).hexdigest() != workspace.sha256
        ):
            raise ManagedConflict("The workspace bytes differ from the reviewed archive")
        if current := self._lookup(key):
            return self._adopt(current, key, digest)
        if workspace is not None and archive is None:
            raise ManagedExecutionError("Provide the exact reviewed workspace archive to start a new job")
        labels = {
            _PREFIX + "version": _VERSION, _PREFIX + "environment": self._environment.id,
            _PREFIX + "revision": self._environment.revision, _PREFIX + "operation": key,
            _PREFIX + "request": digest,
        }
        capabilities = ["SETUID", "SETGID", "KILL"]
        if workspace is not None:
            labels[_PREFIX + "workspace"] = _json(payload["workspace"])
        if "artifacts" in payload:
            labels[_PREFIX + "artifacts"] = _json(payload["artifacts"])
        if workspace is not None or "artifacts" in payload:
            capabilities.append("CHOWN")
        runner = Path(__file__).with_name("_docker_job_runner.py").read_text(encoding="utf-8")
        try:
            container = self._client.containers.create(
                self._image_id, command=["-I", "-u", "-c", runner, _json(payload)],
                entrypoint=["python3"], user="0:0", working_dir="/", name=name, labels=labels,
                network_mode="none", mem_limit="512m", nano_cpus=1_000_000_000, pids_limit=128,
                cap_drop=["ALL"], cap_add=capabilities,
                security_opt=["no-new-privileges"], log_config={"type": "none"},
                stdin_open=False, tty=False, auto_remove=False, init=False, restart_policy={"Name": "no"},
            )
        except self._docker_error as exc:
            # Only the creator sends Start. An older request can still be in
            # flight, and Docker can start an already-exited container again.
            try:
                current = self._lookup(key)
            except ManagedUnavailable:
                current = None
            if current is not None:
                return self._adopt(current, key, digest)
            raise ManagedStartUnknown("Docker creation could not be confirmed for this operation key") from exc
        if workspace is not None:
            try:
                with io.BytesIO() as upload:
                    with tarfile.open(fileobj=upload, mode="w") as tar:
                        staged = tarfile.TarInfo(workspace_archive_name(workspace.sha256))
                        staged.mode = 0o600
                        staged.size = len(archive)
                        tar.addfile(staged, io.BytesIO(archive))
                    if not container.put_archive("/", upload.getvalue()):
                        raise ManagedStartUnknown("Docker did not confirm workspace staging")
            except self._docker_error as exc:
                raise ManagedStartUnknown("Docker did not confirm workspace staging") from exc
        try:
            container.start()
        except self._docker_error as exc:
            try:
                current = self._lookup(key, generation=container.id)
            except ManagedUnavailable:
                current = None
            if current is not None:
                return self._adopt(current, key, digest)
            raise ManagedStartUnknown("Docker start could not be confirmed for this operation key") from exc
        return self._handle(key, container)

    async def start_process(self, request: ProcessRequest, *, archive: bytes | None = None) -> ProcessHandle:
        return await asyncio.to_thread(self._start, request, archive)

    def _file(self, container, name: str, limit: int) -> bytes | None:
        try:
            chunks, _ = container.get_archive(f"/run/llmcore-job/{name}", chunk_size=65536)
            archive = bytearray()
            try:
                for chunk in chunks:
                    archive.extend(chunk)
                    if len(archive) > limit + 65536:
                        raise ManagedExecutionError("Docker job output exceeds its bound")
            finally:
                if close := getattr(chunks, "close", None):
                    close()
        except self._not_found:
            return None
        except self._docker_error as exc:
            raise ManagedUnavailable("Could not read retained data from the original Docker job") from exc
        try:
            with tarfile.open(fileobj=io.BytesIO(archive), mode="r:") as tar:
                entry = tar.next()
                if entry is None or not entry.isreg() or entry.name != name or not 0 <= entry.size <= limit:
                    raise ManagedExecutionError("Invalid Docker job file")
                with tar.extractfile(entry) as stream:
                    return stream.read()
        except (tarfile.TarError, OSError) as exc:
            raise ManagedUnavailable("Docker job file changed during the read") from exc

    def _receipt(self, container):
        raw = self._file(container, "result.json", 4096)
        if raw is None:
            return None
        try:
            result = json.loads(raw)
            if (result["state"] not in _TERMINAL
                    or (result["state"] == "exited") != (type(result["returncode"]) is int)
                    or any(type(result["observed"][stream]) is not int or result["observed"][stream] < 0
                           for stream in _STREAMS)):
                raise ValueError
            return result
        except (TypeError, KeyError, ValueError) as exc:
            raise ManagedExecutionError("Docker job contains an invalid settlement receipt") from exc

    def _status(self, handle, container):
        if container is None:
            return ProcessStatus(handle, "lost", detail="Docker no longer has the recorded generation.")
        label = container.labels.get(_PREFIX + "workspace")
        workspace = WorkspaceInput(**json.loads(label)) if label else None
        if container.status in {"running", "created"}:
            return ProcessStatus(handle, container.status, workspace=workspace)
        if result := self._receipt(container):
            return ProcessStatus(handle, result["state"], result["returncode"], result["detail"], workspace)
        return ProcessStatus(handle, "unknown", detail="Docker stopped without a command settlement receipt.", workspace=workspace)

    def _lookup_status(self, key):
        container = self._lookup(key)
        return self._status(self._handle(key, container), container) if container is not None else None

    async def lookup_operation(self, operation_key: str) -> ProcessStatus | None:
        return await asyncio.to_thread(self._lookup_status, operation_key)

    def _list_operations(self, limit, before) -> OperationPage:
        if type(limit) is not int or not 1 <= limit <= 32:
            raise ManagedExecutionError("List between 1 and 32 managed jobs per page")
        if before is not None and self._bound(before) is None:
            raise ManagedUnavailable("The earlier page's Docker generation was removed. Refresh the list.")
        env = self._environment
        binding = {
            _PREFIX + "version": _VERSION, _PREFIX + "environment": env.id, _PREFIX + "revision": env.revision,
        }
        filters = {"label": [f"{key}={value}" for key, value in binding.items()]}
        if before is not None:
            filters["before"] = before.generation
        try:
            records = self._client.api.containers(all=True, limit=limit + 1, filters=filters)
        except self._docker_error as exc:
            raise ManagedUnavailable("Could not list jobs on the original Docker target") from exc
        operations = []
        for row in records[:limit + 1]:
            labels = row.get("Labels") or {}
            key, generation = labels.get(_PREFIX + "operation"), row.get("Id")
            if (any(labels.get(label) != value for label, value in binding.items())
                    or not isinstance(key, str) or not _OPERATION.fullmatch(key)
                    or not isinstance(generation, str) or not _SHA256.fullmatch(generation)
                    or "/" + self._name(key) not in (row.get("Names") or ())):
                continue
            state = row.get("State")
            if state not in {"created", "running", "paused", "restarting", "removing", "exited", "dead"}:
                state = "unknown"
            operations.append(OperationListing(ProcessHandle(env.id, env.revision, key, generation), state))
        next_before = operations[limit - 1].handle if len(operations) > limit else None
        return OperationPage(tuple(operations[:limit]), next_before)

    async def list_operations(self, limit: int = 16, *, before: ProcessHandle | None = None) -> OperationPage:
        return await asyncio.to_thread(self._list_operations, limit, before)

    async def wait_process(self, handle: ProcessHandle, wait_seconds: float = 0) -> ProcessStatus:
        if (type(wait_seconds) not in (int, float) or not math.isfinite(wait_seconds)
                or not 0 <= wait_seconds <= 10):
            raise ManagedExecutionError("Use a wait from 0 through 10 seconds")
        deadline = time.monotonic() + wait_seconds
        while True:
            result = await asyncio.to_thread(lambda: self._status(handle, self._bound(handle)))
            if result.state not in {"running", "created"} or time.monotonic() >= deadline:
                return result
            await asyncio.sleep(min(0.1, max(0, deadline - time.monotonic())))

    def _read(self, handle, stream, offset, limit) -> OutputPage:
        if stream not in _STREAMS or type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= _MAX_PAGE:
            raise ManagedExecutionError("Use stdout or stderr, a nonnegative cursor and a page up to 32768 bytes")
        container = self._bound(handle)
        if container is None:
            raise ManagedUnavailable("The Docker job generation is unavailable")
        eof = container.status in {"exited", "dead"}
        result = self._receipt(container) if eof else None
        retained = self._file(container, stream, _MAX_OUTPUT)
        if retained is None and result and result["observed"][stream]:
            raise ManagedUnavailable("The settled job's retained output is unavailable")
        data = retained or b""
        if offset > len(data):
            raise ManagedExecutionError("Output cursor is ahead of the retained bytes")
        end = min(len(data), offset + limit)
        dropped = max(0, result["observed"][stream] - len(data)) if result else None
        return OutputPage(stream, offset, end, len(data), data[offset:end], eof and end == len(data), dropped)

    async def read_output(self, handle: ProcessHandle, stream: Stream, offset: int, limit: int) -> OutputPage:
        return await asyncio.to_thread(self._read, handle, stream, offset, limit)

    def _artifact_manifest(self, handle):
        container = self._bound(handle)
        if container is None:
            raise ManagedUnavailable("The Docker job generation is unavailable")
        if container.status not in {"exited", "dead"}:
            raise ManagedExecutionError("Wait for the Docker job to settle before reading its artifacts")
        try:
            paths = _artifact_paths(json.loads(container.labels.get(_PREFIX + "artifacts", "[]")))
        except ValueError as exc:
            raise ManagedExecutionError("Docker job contains invalid artifact declarations") from exc
        if not paths:
            return container, ()
        result = self._receipt(container)
        if result is None:
            raise ManagedUnavailable("The original job has no settlement receipt for artifact collection")
        if result["state"] != "exited":
            return container, tuple(ArtifactReceipt(path, "unavailable") for path in paths)
        rows = result.get("artifacts")
        if not isinstance(rows, list) or len(rows) != len(paths):
            raise ManagedExecutionError("Docker job contains an invalid artifact manifest")
        return container, tuple(_artifact_receipt(path, row) for path, row in zip(paths, rows, strict=True))

    async def list_artifacts(self, handle: ProcessHandle) -> tuple[ArtifactReceipt, ...]:
        return (await asyncio.to_thread(self._artifact_manifest, handle))[1]

    def _read_artifact(self, handle, path) -> ArtifactContent:
        container, manifest = self._artifact_manifest(handle)
        for index, receipt in enumerate(manifest):
            if receipt.path == path:
                if receipt.state != "ready":
                    raise ManagedExecutionError(f"The declared artifact is {receipt.state}")
                data = self._file(container, f"artifact-{index}", receipt.byte_count)
                if data is None or len(data) != receipt.byte_count or hashlib.sha256(data).hexdigest() != receipt.sha256:
                    raise ManagedUnavailable("The retained artifact does not match its settled digest and length")
                return ArtifactContent(receipt, data)
        raise ManagedExecutionError("The requested artifact path was not declared for this job generation")

    async def read_artifact(self, handle: ProcessHandle, path: str) -> ArtifactContent:
        return await asyncio.to_thread(self._read_artifact, handle, path)

    def _cancel(self, handle) -> Literal["accepted", "finished", "unknown"]:
        container = self._bound(handle)
        if container is None:
            return "unknown"
        if container.status in {"exited", "dead"}:
            return "finished"
        if container.status != "running":
            return "unknown"
        try:
            container.kill(signal="SIGTERM")
        except self._docker_error:
            return "unknown"
        return "accepted"

    async def cancel_process(self, handle: ProcessHandle) -> Literal["accepted", "finished", "unknown"]:
        return await asyncio.to_thread(self._cancel, handle)

    def _remove(self, handle) -> None:
        container = self._bound(handle)
        if container is None:
            return
        if container.status not in {"created", "exited", "dead"}:
            raise ManagedExecutionError("Wait for the job to settle before removing its container")
        try:
            container.remove()
        except self._not_found:
            return
        except self._docker_error as exc:
            raise ManagedUnavailable("Could not confirm removal of the original Docker job") from exc

    async def remove_process(self, handle: ProcessHandle) -> None:
        await asyncio.to_thread(self._remove, handle)
