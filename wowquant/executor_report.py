"""Request one portfolio build and return the current safe executor step."""

from contextlib import contextmanager
import fcntl
import json
import os
import signal
import subprocess
import sys
import time

from .store import ROOT

REPORT_LOCK = ROOT / "data/executor-report.lock"
REPORT_LOCK_FD = "WOWQUANT_EXECUTOR_REPORT_LOCK_FD"
REPORT_TIMEOUT_SECONDS = 600
RECEIPT_BUDGET_SECONDS = 8
PUBLICATION_WAIT_SECONDS = 12
REPORT_LOG = ROOT / "data/logs/executor-report.log"


@contextmanager
def report_lock(*, blocking):
    with REPORT_LOCK.open("a") as lock:
        try:
            flags = 0 if blocking else fcntl.LOCK_NB
            fcntl.flock(lock, fcntl.LOCK_EX | flags)
        except BlockingIOError:
            yield None
        else:
            yield lock


def inherits_report_lock():
    try:
        fd = int(os.environ[REPORT_LOCK_FD])
        inherited = os.fstat(fd)
        lock = REPORT_LOCK.stat()
        if (inherited.st_dev, inherited.st_ino) == (lock.st_dev, lock.st_ino):
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
    except (KeyError, ValueError, OSError):
        pass
    return False


def start_report_build(lock, config=None):
    """Transfer the existing exclusive lock to a detached, bounded worker."""
    REPORT_LOG.parent.mkdir(parents=True, exist_ok=True)
    argv = [sys.executable, "-m", "wowquant.executor_report"]
    if config:
        argv.append(config)
    with REPORT_LOG.open("a") as log:
        subprocess.Popen(
            argv, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=log,
            start_new_session=True, pass_fds=(lock.fileno(),),
            env={**os.environ, REPORT_LOCK_FD: str(lock.fileno())},
        )


def _run_report_build(config=None):
    if not inherits_report_lock():
        raise SystemExit("Executor report worker has no verified report lock.")
    entry = [sys.executable, "-m", "wowquant"]
    if config:
        entry.extend(["--config", config])
    started = time.monotonic()
    print(f"Build started at {int(time.time())}", flush=True)
    try:
        with subprocess.Popen(
            [*entry, "report"], cwd=ROOT, start_new_session=True,
            pass_fds=(int(os.environ[REPORT_LOCK_FD]),),
        ) as build:
            try:
                build.wait(timeout=REPORT_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                # Ordinary-fit children also inherit the report lock. End
                # the whole build before handing the lock to a new request.
                try:
                    os.killpg(build.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                raise
    except subprocess.TimeoutExpired:
        print("Executor report worker exceeded its build timeout.", flush=True)
        raise SystemExit(124)
    elapsed = time.monotonic() - started
    print(f"Build finished at {int(time.time())} in {elapsed:.3f}s with exit code {build.returncode}", flush=True)
    raise SystemExit(build.returncode)


def wait_for_report_release(deadline):
    """Observe the running worker without starting or interrupting it."""
    while True:
        with report_lock(blocking=False) as lock:
            if lock is not None:
                return True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        time.sleep(min(0.25, remaining))


def _receipt_step(result):
    quote = result.get("quote_pass") or {}
    compact = result.get("compact_decision") or {}
    step = quote if quote.get("handled") else compact
    return step if step and not step.get("fallback_to_legacy") else result["task"]


def report_receipt(station, vendor_at=None, config=None, *, await_publication=None):
    started_at = int(time.time())
    deadline = time.monotonic() + RECEIPT_BUDGET_SECONDS
    entry = [sys.executable, "-m", "wowquant"]
    command_prefix = ["./wowq"]
    if config:
        entry.extend(["--config", config])
        command_prefix.extend(["--config", config])
    task_args = ["next-task", "--station", station]
    if vendor_at:
        task_args.extend(["--vendor-at", vendor_at])

    def decision(*, pending_since=None):
        remaining = deadline - time.monotonic()
        argv = [*entry, *task_args]
        if pending_since is not None:
            argv.extend(("--forecast-pending", str(pending_since)))
        if remaining <= 0:
            raise subprocess.TimeoutExpired(argv, RECEIPT_BUDGET_SECONDS)
        return json.loads(subprocess.check_output(argv, cwd=ROOT, text=True, timeout=remaining))

    def finish(status, *, result=None, error=None, forecast_pending=False):
        step = _receipt_step(result) if result else {}
        recheck_argv = [*command_prefix, *task_args]
        if forecast_pending and step.get("kind") == "wait":
            baseline = result.get("report_ts") or await_publication or 0
            recheck_argv = [*command_prefix, "report", "--receipt", "--await-publication", str(baseline),
                            *task_args[1:]]
            step = {**step, "command_argv": recheck_argv,
                    "checks": ["Run command_argv to wait for forecast publication and get the next task."]}
        return {
            "schema": "wowquant.executor_report.v1",
            "status": status,
            "started_at": started_at,
            "finished_at": int(time.time()),
            "report_ts": result.get("report_ts") if result else None,
            "next_step": step,
            "recheck_argv": recheck_argv,
            **({"error": error} if error else {}),
            **({"market_forecast_pending": True} if forecast_pending else {}),
        }

    try:
        if await_publication is not None:
            latest = decision(pending_since=await_publication)
            if (latest.get("report_ts") or 0) > await_publication:
                return finish("completed", result=latest)
            if _receipt_step(latest).get("kind") != "wait":
                return finish("decision_changed", result=latest, forecast_pending=True)
            finished = wait_for_report_release(time.monotonic() + PUBLICATION_WAIT_SECONDS)
            deadline = time.monotonic() + RECEIPT_BUDGET_SECONDS
            refreshed = decision(pending_since=None if finished else await_publication)
            if (refreshed.get("report_ts") or 0) > await_publication:
                return finish("completed", result=refreshed)
            return finish("decision_changed", result=refreshed, forecast_pending=not finished)

        latest = decision()
        quote = latest.get("quote_pass") or {}
        if (quote.get("action") not in {"run_report", "reprice_or_recheck"}
                or (quote.get("command_argv") or [])[:2] != ["./wowq", "report"]):
            return finish("decision_changed", result=latest)
        with report_lock(blocking=False) as lock:
            if lock is not None:
                start_report_build(lock, config)
        baseline = latest.get("report_ts") or 0
        refreshed = decision(pending_since=baseline)
        if (refreshed.get("report_ts") or 0) > baseline:
            return finish("completed", result=refreshed)
        return finish("decision_changed", result=refreshed, forecast_pending=True)
    except subprocess.TimeoutExpired:
        return finish("report_timeout")
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        return finish("recheck_required", error=str(exc)[-1000:])


if __name__ == "__main__":
    _run_report_build(*sys.argv[1:])
