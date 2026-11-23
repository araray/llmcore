"""Exercise Docker admission when transport replies are lost."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from llmcore.agents.sandbox.managed import (
    ManagedConflict,
    ManagedExecutionError,
    ManagedStartUnknown,
    ProcessRequest,
)
from llmcore.agents.sandbox.managed_docker import DockerManagedExecution
from llmcore.agents.sandbox.managed_workspace import pack_workspace

docker = pytest.importorskip("docker")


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
@pytest.mark.parametrize("cut", ["after-create", "after-start"])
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
