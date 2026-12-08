import json
import subprocess

import pytest

from wowquant import executor_report


@pytest.mark.parametrize(("scenario", "status"), [
    ("publish_during_request", "completed"),
    ("same_vintage", "decision_changed"),
    ("already_current", "decision_changed"),
    ("blocked", "decision_changed"),
    ("existing_worker", "decision_changed"),
    ("startup_fails", "recheck_required"),
    ("deadline", "report_timeout"),
])
def test_report_receipt_returns_one_safe_step(tmp_path, monkeypatch, scenario, status):
    monkeypatch.setattr(executor_report, "REPORT_LOCK", tmp_path / "report.lock")
    requested = {
        "report_ts": 40, "task": {"kind": "refresh_report"},
        "quote_pass": {"action": "run_report", "command_argv": ["./wowq", "report"]},
    }
    ready = {
        "report_ts": 50, "task": {"kind": "continue_claim"},
        "compact_decision": {"action": "post_claim_output", "limits": {"quantity": 20}},
    }
    pending = {"report_ts": 40, "task": {"kind": "refresh_bags"}}
    blocked = {"report_ts": 40, "task": {"kind": "owner_control"}}
    before = {"already_current": ready, "blocked": blocked}.get(scenario, requested)
    after = ready if scenario == "publish_during_request" else pending
    snapshots = iter([before, after])
    calls = []

    def read_task(argv, **kwargs):
        if scenario == "deadline":
            raise subprocess.TimeoutExpired(argv, kwargs["timeout"])
        assert 0 < kwargs["timeout"] <= executor_report.RECEIPT_BUDGET_SECONDS
        calls.append(argv)
        return json.dumps(next(snapshots))

    monkeypatch.setattr(subprocess, "check_output", read_task)
    started = []

    def start(lock, config):
        started.append(config)
        assert lock.fileno() >= 0
        with executor_report.report_lock(blocking=False) as competing:
            assert competing is None
        if scenario == "startup_fails":
            raise OSError("cannot start worker")

    monkeypatch.setattr(executor_report, "start_report_build", start)
    if scenario == "existing_worker":
        with executor_report.report_lock(blocking=False) as lock:
            assert lock
            receipt = executor_report.report_receipt("auction_house")
    else:
        receipt = executor_report.report_receipt("auction_house")

    assert receipt["status"] == status
    assert len(started) == int(scenario in {"publish_during_request", "same_vintage", "startup_fails"})
    if scenario in {"same_vintage", "existing_worker", "publish_during_request"}:
        assert calls[-1][-2:] == ["--forecast-pending", "40"]
    if status == "completed":
        assert receipt["report_ts"] == 50
        assert receipt["next_step"] == ready["compact_decision"]
    if scenario in {"same_vintage", "existing_worker"}:
        assert receipt["market_forecast_pending"] is True
        assert receipt["report_ts"] == 40
        assert receipt["next_step"] == pending["task"]
    else:
        assert "market_forecast_pending" not in receipt
    if status in {"recheck_required", "report_timeout"}:
        assert not receipt["next_step"]


def test_start_report_build_inherits_lock_and_detaches(tmp_path, monkeypatch):
    monkeypatch.setattr(executor_report, "REPORT_LOCK", tmp_path / "report.lock")
    monkeypatch.setattr(executor_report, "REPORT_LOG", tmp_path / "logs" / "worker.log")
    calls = []

    def launch(argv, **kwargs):
        calls.append(argv)
        assert kwargs["start_new_session"] is True
        assert len(kwargs["pass_fds"]) == 1
        assert kwargs["env"][executor_report.REPORT_LOCK_FD] == str(kwargs["pass_fds"][0])

    monkeypatch.setattr(subprocess, "Popen", launch)
    with executor_report.report_lock(blocking=False) as lock:
        executor_report.start_report_build(lock, "custom.json")
    assert calls[0][-2:] == ["wowquant.executor_report", "custom.json"]


@pytest.mark.parametrize("released", [True, False])
def test_idle_report_receipt_waits_on_the_existing_build(tmp_path, monkeypatch, released):
    monkeypatch.setattr(executor_report, "REPORT_LOCK", tmp_path / "report.lock")
    to_build = {
        "report_ts": 40,
        "task": {"kind": "refresh_report"},
        "quote_pass": {"handled": True, "action": "run_report", "command_argv": ["./wowq", "report"]},
    }
    pending = {"report_ts": 40, "task": {"kind": "wait", "reason": "Forecast building."}}
    new = {
        "report_ts": 50,
        "task": {"kind": "refresh_books"},
        "quote_pass": {"handled": True, "action": "run_scan_pass"},
    }
    snapshots = iter([to_build, pending, pending, new if released else pending])
    reads = []
    workers = []
    waits = []

    def read(argv, **kwargs):
        reads.append(argv)
        return json.dumps(next(snapshots))

    def wait(deadline):
        waits.append(deadline)
        return released

    monkeypatch.setattr(subprocess, "check_output", read)
    monkeypatch.setattr(executor_report, "start_report_build", lambda *args: workers.append(args))
    monkeypatch.setattr(executor_report, "wait_for_report_release", wait)
    initial = executor_report.report_receipt("auction_house", "merchant", "cfg.json")
    continuation = ["./wowq", "--config", "cfg.json", "report", "--receipt", "--await-publication", "40",
                    "--station", "auction_house", "--vendor-at", "merchant"]
    assert initial["next_step"]["command_argv"] == initial["recheck_argv"] == continuation
    continued = executor_report.report_receipt("auction_house", "merchant", "cfg.json", await_publication=40)
    assert len(workers) == len(waits) == 1
    assert reads[2][-2:] == ["--forecast-pending", "40"]
    if released:
        assert continued["status"] == "completed"
        assert continued["next_step"] == new["quote_pass"]
        assert "--forecast-pending" not in reads[3]
    else:
        assert continued["market_forecast_pending"] is True
        assert continued["next_step"]["command_argv"] == continuation


def test_wait_for_report_release_observes_the_same_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(executor_report, "REPORT_LOCK", tmp_path / "report.lock")
    lock_context = executor_report.report_lock(blocking=False)
    assert lock_context.__enter__() is not None
    checks = []

    def sleep(seconds):
        assert seconds <= 0.25
        checks.append(seconds)
        lock_context.__exit__(None, None, None)

    monkeypatch.setattr(executor_report.time, "sleep", sleep)
    assert executor_report.wait_for_report_release(executor_report.time.monotonic() + 2)
    assert checks == [0.25]
