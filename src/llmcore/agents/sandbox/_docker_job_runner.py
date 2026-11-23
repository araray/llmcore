"""Worker run as PID 1 inside a managed Docker container."""

import json
import os
import selectors
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

SPOOL = Path("/run/llmcore-job")
STREAMS = ("stdout", "stderr")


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
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, user=65534, group=65534,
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
