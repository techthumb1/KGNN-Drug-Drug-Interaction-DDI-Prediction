"""Run both isolated application runtimes behind one origin; fail as one unit."""

import os
import signal
import subprocess
import time
from contextlib import suppress
from pathlib import Path


def supervise(commands):
    processes = []
    stopping = False

    def stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    result = 0
    try:
        for command, options in commands:
            processes.append(subprocess.Popen(command, start_new_session=True, **options))
        while not stopping:
            for process in processes:
                code = process.poll()
                if code is not None:
                    print(f"Service {process.args[0]} exited ({code}); stopping container", flush=True)
                    result, stopping = code or 1, True
                    break
            if not stopping:
                time.sleep(0.2)
    finally:
        for process in processes:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
        deadline = time.monotonic() + 20
        for process in processes:
            try:
                process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    return result


def main():
    data = Path("/data/workbench")
    data.mkdir(parents=True, exist_ok=True)
    os.chown(data, 10001, 10001)
    os.chmod(data, 0o700)
    # The evidence service receives no legacy DrugBank URL or Flask session key.
    workbench_env = {
        key: value for key, value in os.environ.items()
        if key.startswith("WORKBENCH_") or key in {"PATH", "LANG", "APP_REVISION", "PYTHONUNBUFFERED"}
    }
    return supervise([
        (["gunicorn", "run:app", "--bind=127.0.0.1:8081", "--workers=1", "--timeout=600"], {}),
        (["/opt/workbench/.venv/bin/python", "-m", "uvicorn", "workbench.api:app",
          "--host", "127.0.0.1", "--port", "8000", "--no-access-log"],
         {"cwd": "/opt/workbench", "user": 10001, "group": 10001, "extra_groups": [], "env": workbench_env}),
        (["nginx", "-g", "daemon off;"], {}),
    ])


if __name__ == "__main__":
    raise SystemExit(main())
