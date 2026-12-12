"""Per-instance wall-clock budget for Linux service-generation workflows."""
import json
import multiprocessing
import os
from pathlib import Path
import signal
import tempfile
import time

SERVICE_GENERATION_BUDGET = 1800
EVALUATION_BUILD_TIMEOUT = 600


def _worker(function, args, kwargs, result_path):
    # Subprocesses launched by repository analysis and repair inherit this group.
    os.setsid()
    try:
        payload = {"status": "completed", "result": function(*args, **kwargs)}
    except BaseException as exc:
        payload = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
    Path(result_path).write_text(json.dumps(payload, ensure_ascii=False))


def _stop_group(pid):
    try:
        os.killpg(pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    time.sleep(0.1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass


def run_generation(function, *args, budget=SERVICE_GENERATION_BUDGET, **kwargs):
    """Run one complete attempt, including its internal calls and repair retries.

    The parent enforces the budget independently of child-stage timeouts.
    Termination includes the worker's process group. No additional attempt is made.
    """
    if budget <= 0:
        raise ValueError("The service-generation budget must be positive")
    with tempfile.TemporaryDirectory(prefix="amq-generation-") as tmp:
        result_path = str(Path(tmp) / "result.json")
        process = multiprocessing.get_context("fork").Process(
            target=_worker, args=(function, args, kwargs, result_path))
        started = time.monotonic()
        process.start()
        try:
            process.join(max(0, budget - (time.monotonic() - started)))
            if process.is_alive():
                payload = {"status": "timeout", "error": "Service-generation budget exhausted"}
            elif Path(result_path).exists():
                payload = json.loads(Path(result_path).read_text())
            else:
                payload = {"status": "error", "error": f"Worker exited with code {process.exitcode}"}
            elapsed = time.monotonic() - started
        finally:
            _stop_group(process.pid)
            # Also covers a worker interrupted before it established its group.
            if process.is_alive():
                process.kill()
            process.join()
            process.close()
        return dict(payload, budget_s=budget, elapsed_s=elapsed)
