"""Worker run as PID 1 inside a managed Docker container."""

import hashlib
import json
import os
import selectors
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from contextlib import suppress
from pathlib import Path

SPOOL = Path("/run/llmcore-job")
STREAMS = ("stdout", "stderr")
SNAPSHOT_ROOT = "/llmcore-workspace"
MAX_WORKSPACE_ARCHIVE = 32 * 1024 * 1024
MAX_WORKSPACE_FILES = 4096
_UID = 65534


def workspace_path(name):
    if (
        not isinstance(name, str) or not name or not name.isprintable()
        or len(name.encode("utf-8")) > 1024 or "\\" in name
        or any(part.casefold() in {"", ".", "..", ".git"} for part in name.split("/"))
    ):
        raise ValueError("Invalid workspace file path")
    return name


def workspace_archive_name(digest):
    return f"llmcore-input-{digest}.tar"


def _install_workspace(binding):
    source = Path("/") / workspace_archive_name(binding["sha256"])
    destination = Path(SNAPSHOT_ROOT)
    destination.mkdir(mode=0o700)
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "rb") as staged:
        if os.fstat(staged.fileno()).st_size != binding["byte_count"]:
            raise ValueError("Staged workspace size changed")
        digest = hashlib.sha256()
        while block := staged.read(65536):
            digest.update(block)
        if digest.hexdigest() != binding["sha256"]:
            raise ValueError("Staged workspace digest changed")
        staged.seek(0)
        with tarfile.open(fileobj=staged, mode="r:") as archive:
            for count, member in enumerate(archive, 1):
                if count > MAX_WORKSPACE_FILES or member.type != tarfile.REGTYPE or member.mode not in (0o644, 0o755):
                    raise ValueError("Invalid workspace archive entry")
                target = destination / workspace_path(member.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as incoming, target.open("xb") as output:
                    shutil.copyfileobj(incoming, output, length=65536)
                target.chmod(member.mode)
                os.chown(target, _UID, _UID)
    source.unlink()
    for directory, _, _ in os.walk(destination, topdown=False):
        os.chmod(directory, 0o755)
        os.chown(directory, _UID, _UID)


def _receipt(state, returncode, observed, detail=None):
    temporary = SPOOL / "settling.json"
    temporary.write_text(json.dumps({
        "state": state, "returncode": returncode, "observed": observed, "detail": detail,
    }), encoding="utf-8")
    temporary.replace(SPOOL / "result.json")


def main():
    request = json.loads(sys.argv[1])
    observed = dict.fromkeys(STREAMS, 0)
    cancelled = False

    def cancel(*_):
        nonlocal cancelled
        cancelled = True

    signal.signal(signal.SIGTERM, cancel)
    SPOOL.mkdir(mode=0o700)
    try:
        if binding := request.get("workspace"):
            try:
                _install_workspace(binding)
            except (OSError, ValueError, tarfile.TarError):
                _receipt("failed", None, observed, "The staged workspace could not be verified inside Docker.")
                return
        root = os.path.realpath(request["root"])
        cwd = os.path.realpath(os.path.join(root, request["cwd"]))
        if not os.path.isdir(cwd) or os.path.commonpath((root, cwd)) != root:
            _receipt("failed", None, observed, "The requested working directory is unavailable inside the image.")
            return
        if cancelled:
            _receipt("cancelled", None, observed)
            return
        env = {"PATH": os.environ["PATH"], **dict(request["environment"])}
        child = subprocess.Popen(
            request["argv"], cwd=cwd, env=env, stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, user=_UID, group=_UID,
            extra_groups=(), start_new_session=True,
        )
    except (OSError, ValueError):
        _receipt("failed", None, observed, "The command could not start inside the image.")
        return

    state = "exited"
    deadline = time.monotonic() + request["timeout_seconds"]
    with (
        selectors.DefaultSelector() as selector,
        (SPOOL / "stdout").open("wb", buffering=0) as stdout,
        (SPOOL / "stderr").open("wb", buffering=0) as stderr,
    ):
        selector.register(child.stdout, selectors.EVENT_READ, ("stdout", stdout))
        selector.register(child.stderr, selectors.EVENT_READ, ("stderr", stderr))
        while selector.get_map() or child.poll() is None:
            if cancelled or time.monotonic() >= deadline:
                state = "cancelled" if cancelled else "timed_out"
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                # Returning from PID 1 also tears down other groups in the container.
                break
            if not selector.get_map():
                time.sleep(0.05)
                continue
            for key, _ in selector.select(timeout=0.05):
                chunk = os.read(key.fd, 32768)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                stream, output = key.data
                remaining = max(0, request["output_limit"] - observed[stream])
                if remaining:
                    output.write(chunk[:remaining])
                observed[stream] += len(chunk)
    _receipt(state, child.returncode if state == "exited" else None, observed)


if __name__ == "__main__":
    main()
