"""Exercise Docker admission when transport replies are lost."""

import hashlib
import io
import json
import tarfile
from dataclasses import replace
from types import SimpleNamespace

import pytest

from llmcore.agents.sandbox.managed import (
    ManagedConflict,
    ManagedExecutionError,
    ManagedStartUnknown,
    ManagedUnavailable,
    ProcessRequest,
)
from llmcore.agents.sandbox.managed_docker import DockerManagedExecution
from llmcore.agents.sandbox.managed_workspace import pack_workspace

docker = pytest.importorskip("docker")
requests_errors = pytest.importorskip("requests.exceptions")


class Engine:
    def __init__(self, cut):
        self.cut = cut
        self.containers = self
        self.entries = {}
        self.starts = 0
        self.images = SimpleNamespace(get=lambda _: SimpleNamespace(id="sha256:image", attrs={"Config": {}}))

    def info(self):
        return {"OSType": "linux", "ID": "fixture-engine"}

    def get(self, key):
        try:
            return self.entries[key]
        except KeyError:
            raise docker.errors.NotFound("missing") from None

    def create(self, image, *, name, labels, **settings):
        assert image == "sha256:image"
        assert settings["network_mode"] == "none" and settings["auto_remove"] is False
        container = SimpleNamespace(id="a" * 64, status="created", labels=labels)

        def start():
            self.starts += 1
            container.status = "running"
            if self.cut == "after-start":
                raise docker.errors.DockerException("reply lost")
            if self.cut == "after-start-transport":
                raise requests_errors.ConnectionError("connection lost")

        def put_archive(path, data):
            assert path == "/" and isinstance(data, bytes)
            if self.cut == "after-stage":
                raise docker.errors.DockerException("upload reply lost")
            return True

        container.start = start
        container.put_archive = put_archive
        self.entries[name] = self.entries[container.id] = container
        if self.cut == "after-create":
            raise docker.errors.DockerException("reply lost")
        return container


@pytest.mark.asyncio
@pytest.mark.parametrize("cut", ["after-create", "after-start", "after-start-transport"])
async def test_lost_ack_does_not_issue_a_second_start(cut):
    engine = Engine(cut)
    first = DockerManagedExecution(engine, image="fixture", scope="workspace")
    request = ProcessRequest("operation", first.describe_environment().revision, ("echo", "fixture"))
    if cut == "after-create":
        with pytest.raises(ManagedStartUnknown):
            await first.start_process(request)
    else:
        first_handle = await first.start_process(request)

    second = DockerManagedExecution(engine, image="fixture", scope="workspace")
    observed = await second.lookup_operation(request.operation_key)
    if cut == "after-create":
        assert observed.state == "created" and engine.starts == 0
        with pytest.raises(ManagedStartUnknown):
            await second.lookup_start(request)
        with pytest.raises(ManagedStartUnknown):
            await second.start_process(request)
    else:
        assert observed.state == "running" and observed.handle == first_handle
        assert await second.lookup_start(request) == first_handle
        assert await second.start_process(request) == first_handle
        assert engine.starts == 1
    with pytest.raises(ManagedConflict, match="different request"):
        await second.start_process(replace(request, argv=("echo", "changed")))
    with pytest.raises(ManagedConflict, match="different request"):
        await second.lookup_start(replace(request, argv=("echo", "changed")))
    assert await second.lookup_start(replace(request, operation_key="absent")) is None
    other = DockerManagedExecution(engine, image="fixture", scope="other workspace")
    assert await other.lookup_operation(request.operation_key) is None
    with pytest.raises(ManagedConflict, match="different execution target"):
        await other.wait_process(observed.handle)


@pytest.mark.asyncio
async def test_workspace_upload_has_exact_bytes_and_uncertain_upload_never_starts():
    engine = Engine("after-stage")
    provider = DockerManagedExecution(engine, image="fixture", scope="workspace")
    identity, archive = pack_workspace([("src/probe", True, b"approved")], revision="fixture")
    request = ProcessRequest("workspace", provider.describe_environment().revision, ("src/probe",), workspace=identity)
    with pytest.raises(ManagedConflict, match="bytes differ"):
        await provider.start_process(request, archive=archive[:-1] + b"x")
    assert await provider.lookup_start(request) is None and not engine.entries
    with pytest.raises(ManagedStartUnknown, match="workspace staging"):
        await provider.start_process(request, archive=archive)
    assert (await provider.lookup_operation("workspace")).workspace == identity
    with pytest.raises(ManagedStartUnknown):
        await provider.lookup_start(request)
    assert engine.starts == 0


@pytest.mark.parametrize("path", ["../probe", "/probe", "src/.git/config"])
def test_workspace_archive_rejects_reserved_or_outside_paths(path):
    with pytest.raises(ManagedExecutionError, match="Invalid workspace file path"):
        pack_workspace([(path, False, b"probe")])


@pytest.mark.asyncio
async def test_artifacts_bind_declared_paths_to_generation_and_settlement():
    engine = Engine(None)
    provider = DockerManagedExecution(engine, image="fixture", scope="workspace")
    request = ProcessRequest("build", provider.describe_environment().revision, ("echo", "fixture"))
    for paths in (("/absolute",), ("../outside",), ("repeat", "repeat")):
        with pytest.raises(ManagedExecutionError):
            await provider.start_process(replace(request, artifacts=paths))
    assert not engine.entries
    request = replace(request, artifacts=("pkg/blob", "absent"))
    handle = await provider.start_process(request)
    with pytest.raises(ManagedExecutionError, match="settle"):
        await provider.list_artifacts(handle)
    with pytest.raises(ManagedConflict, match="different request"):
        await provider.lookup_start(replace(request, artifacts=("pkg/blob",)))
    container = engine.get(handle.generation)
    container.status = "exited"
    exact = b"\xff\x00output"
    binary = {
        "artifact-0": exact,
        "result.json": json.dumps({
            "state": "exited", "returncode": 0, "observed": {"stdout": 0, "stderr": 0}, "detail": None,
            "artifacts": [{"state": "ready", "byte_count": len(exact), "sha256": hashlib.sha256(exact).hexdigest()},
                          {"state": "missing"}],
        }).encode(),
    }

    def get_archive(path, *, chunk_size):
        name = path.removeprefix("/run/llmcore-job/")
        data = binary[name]
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode="w") as bundle:
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            bundle.addfile(entry, io.BytesIO(data))
        return iter([archive.getvalue()]), {}

    container.get_archive = get_archive
    ready, absent = await provider.list_artifacts(handle)
    assert (ready.path, ready.state, absent.state) == ("pkg/blob", "ready", "missing")
    assert (await provider.read_artifact(handle, "pkg/blob")).data == exact
    with pytest.raises(ManagedExecutionError, match="was not declared"):
        await provider.read_artifact(handle, "different")
    binary["artifact-0"] = b"." * len(exact)
    with pytest.raises(ManagedUnavailable, match="settled digest"):
        await provider.read_artifact(handle, "pkg/blob")
