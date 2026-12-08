import json
from datetime import UTC, datetime
import sys

import pytest

from research.executor_time.reasoning_audit import (
    active_intervals, availability_coverage, executor_commands, main, receipt_activity, receipt_interval_reasoning,
)


def test_terminal_receipts_end_the_previous_scheduler_interval(tmp_path):
    def save(name, receipt):
        (tmp_path / f"{name}.json").write_text(json.dumps(receipt))

    save("starting-decision", {
        "schema": "wowquant.next_task.v1", "as_of": 100, "station": "auction_house",
        "task": {"kind": "continue_claim"},
        "compact_decision": {"action": "craft_claim_order", "workflow": "craft_claim", "status": "ready"},
    })
    save("craft-wake", {
        "schema": "wowquant.craft_watch.v1", "status": "checkpoint_observed", "observed_at": 108,
        "next_step": {
            "schema": "wowquant.executor_decision.v1", "as_of": 110, "station": "auction_house",
            "action": "post_claim_output", "workflow": "craft_claim", "status": "ready",
            "event": {"legacy_task_kind": "continue_claim"},
        },
    })
    save("report-done", {
        "schema": "wowquant.executor_report.v1", "status": "completed", "finished_at": 121,
        "next_step": {
            "schema": "wowquant.quote_pass.v1", "as_of": 120, "handled": True,
            "task_kind": "refresh_books", "action": "run_scan_pass", "status": "ready_to_scan",
        },
    })
    save("report-failed", {
        "schema": "wowquant.executor_report.v1", "status": "report_failed", "finished_at": 125,
        "next_step": {"kind": "wait"},
    })
    post = {"schema": "wowquant.post_observe.v1", "status": "listing_observed", "auction_id": 123,
            "wallet_observed_at": 113}
    save("posting-observation", post)
    save("posting-observation-copy", post)

    activity, timeline = receipt_activity(tmp_path, 100_000, 130_000)
    assert activity["terminal_receipts"] == {"craft_watch": 1, "report_receipt": 1, "post_observe": 1}
    assert list(sorted(timeline)) == [100_000, 110_000, 120_000]
    intervals, _ = receipt_interval_reasoning(timeline, [(111_000, 113_000)], 100_000, 130_000)
    assert {row["path"]: row["reasoning_seconds"] for row in intervals} == {
        "compact:craft_claim_order": 0,
        "watch:post_claim_output": 2,
        "quote:run_scan_pass": 0,
    }


def test_executor_commands_only_counts_invoked_post_observers():
    parsed = [{"cmd": "cd /repo\n./wowq post-observe --wait-seconds 20"},
              {"cmd": "./wowq post-observe --help"},
              {"cmd": "printf './wowq post-observe --wait-seconds 20'"}]
    assert list(executor_commands(parsed)) == ["post-observe", "post_observe_help"]


def test_streamed_checkpoint_and_collect_receipt_label_reasoning(tmp_path):
    ready = {
        "schema": "wowquant.executor_decision.v1", "as_of": 105, "station": "auction_house",
        "action": "craft_claim_order", "workflow": "craft_claim", "status": "ready",
        "event": {"legacy_task_kind": "continue_claim"},
    }
    post = {"schema": "wowquant.post_observe.v1", "status": "listing_observed",
            "auction_id": 123, "wallet_observed_at": 108}
    checkpoint = {"schema": "wowquant.craft_watch.v1", "status": "queue_target_observed",
                  "next_step": {**ready, "as_of": 120, "status": "wait",
                                "action": "capture_claim_checkpoint_after_queue"}}
    (tmp_path / "collection.json").write_text(json.dumps({
        "schema": "wowquant.executor_collect.v1", "status": "collected", "next_step": ready,
    }))
    stream = tmp_path / "posted-and-watched.jsonl"
    stream.write_text("\n".join(map(json.dumps, [post, checkpoint])) + '\n{"unfinished":')
    (tmp_path / "zz-post-copy.json").write_text(json.dumps(post))

    activity, timeline = receipt_activity(tmp_path, 100_000, 130_000)
    assert activity["terminal_receipts"] == {"collect_receipt": 1, "post_observe": 1, "craft_watch": 1}
    assert sorted(timeline) == [105_000, 120_000]
    intervals, _ = receipt_interval_reasoning(timeline, [(117_000, 123_000)], 100_000, 130_000)
    assert {row["path"]: row["reasoning_seconds"] for row in intervals} == {
        "unknown": 0, "compact:craft_claim_order": 3, "watch:capture_claim_checkpoint_after_queue": 3,
    }


def test_availability_uses_advancing_samples_and_does_not_double_count(tmp_path):
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"

    def save(path, samples):
        path.write_text("\n".join(json.dumps({"at": at, "bag_observed_at": seen, "fresh": fresh})
                                  for at, seen, fresh in samples))

    save(first, [(100, 99, True), (130, 125, True), (160, 125, True), (190, 125, False),
                 (220, 219, True), (250, 249, True), (310, 308, True)])
    save(second, [(115, 111, True), (145, 142, True)])
    intervals = [(100_000, 140_000), (145_000, 310_000)]
    assert availability_coverage([first, second], intervals) == {
        "seconds_bracketed_by_fresh_game_captures": 70,
        "seconds_without_capture_brackets": 135,
    }


def test_confirmed_window_excludes_owner_control_and_capture_gaps():
    captures = [(100_000, 120_000), (130_000, 160_000), (170_000, 210_000)]
    periods = [(110_000, 140_000)]
    assert active_intervals(102_000, 210_000, periods, 40, captures=captures) == (
        [(102_000, 110_000), (140_000, 160_000), (170_000, 182_000)], True,
    )
    assert active_intervals(102_000, 180_000, periods, 40, captures=captures) == (
        [(102_000, 110_000), (140_000, 160_000), (170_000, 180_000)], False,
    )


@pytest.mark.parametrize("end, threshold, seconds, complete, target_met", [
    (205, .30, 45, False, False),
    (225, .08, 60, True, False),
    (225, .30, 60, True, True),
])
def test_gate_cannot_pass_on_missing_captures_or_hide_reasoning_in_gaps(
    tmp_path, monkeypatch, capsys, end, threshold, seconds, complete, target_met,
):
    def stamp(at):
        return datetime.fromtimestamp(at, UTC).isoformat()

    captures = tmp_path / "captures.jsonl"
    captures.write_text("".join(
        json.dumps({"at": at, "bag_observed_at": at - 1, "fresh": True}) + "\n"
        for at in (100, 130, 190, 220)
    ))
    journal = tmp_path / "journal.jsonl"
    journal.touch()
    log = tmp_path / "executor.jsonl"
    records = [{
        "timestamp": stamp(end_at),
        "payload": {"type": "item_completed", "item": {"type": "Reasoning"},
                    "started_at_ms": start_at * 1000, "completed_at_ms": end_at * 1000},
    } for start_at, end_at in ((110, 112), (145, 155))]
    records.append({"timestamp": stamp(235)})
    log.write_text("".join(json.dumps(record, separators=(",", ":")) + "\n" for record in records))
    monkeypatch.setattr(sys, "argv", [
        "reasoning-audit", "--log", str(log), "--start", stamp(100), "--end", stamp(end),
        "--journal", str(journal), "--availability", str(captures), "--active-seconds", "60",
        "--target-fraction", str(threshold), "--require-game-captures",
    ])
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["eligible_seconds"] == seconds
    assert result["active_window_complete"] is complete
    assert result["reasoning_fraction"] == 2 / seconds
    assert result["reasoning_fraction_including_capture_gaps"] == 12 / seconds
    assert result["target_met"] is target_met
