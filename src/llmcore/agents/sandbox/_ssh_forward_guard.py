"""Own one SSH process until the requesting Python process closes its pipe."""

import select
import shutil
import subprocess
import sys
from contextlib import suppress


def main(directory, command):
    try:
        with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL) as child:
            try:
                while child.poll() is None:
                    if select.select([sys.stdin], [], [], 0.1)[0]:
                        break  # The client only uses the pipe for ownership, never for traffic.
                return child.returncode or 0
            finally:
                if child.poll() is None:
                    with suppress(ProcessLookupError):
                        child.terminate()
                    try:
                        child.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        child.kill()
    finally:
        shutil.rmtree(directory, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2:]))
