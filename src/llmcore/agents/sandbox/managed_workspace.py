"""Build a deterministic, bounded archive of regular managed workspace files."""

import hashlib
import io
import tarfile
from collections.abc import Iterable

from ._docker_job_runner import MAX_WORKSPACE_ARCHIVE, MAX_WORKSPACE_FILES, workspace_path
from .managed import ManagedExecutionError, WorkspaceInput


def pack_workspace(files: Iterable[tuple[str, bool, bytes]], *, revision: str | None = None) -> tuple[WorkspaceInput, bytes]:
    buffer = io.BytesIO()
    names = set()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for path, executable, data in files:
            try:
                workspace_path(path)
            except (ValueError, UnicodeError) as exc:
                raise ManagedExecutionError("Invalid workspace file path") from exc
            if path in names or len(names) >= MAX_WORKSPACE_FILES:
                raise ManagedExecutionError("Workspace has duplicated paths or too many files")
            if not isinstance(data, bytes) or buffer.tell() + len(data) + 2048 > MAX_WORKSPACE_ARCHIVE:
                raise ManagedExecutionError("Workspace archive exceeds 32 MiB")
            names.add(path)
            entry = tarfile.TarInfo(path)
            entry.mode = 0o755 if executable else 0o644
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    if not names or buffer.tell() > MAX_WORKSPACE_ARCHIVE:
        raise ManagedExecutionError("Workspace archive is empty or exceeds 32 MiB")
    result = buffer.getvalue()
    return WorkspaceInput(hashlib.sha256(result).hexdigest(), len(result), revision), result
