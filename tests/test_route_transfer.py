from pathlib import Path

import pytest

from wowquant import route_transfer


@pytest.mark.parametrize(
    ("released", "next_start", "pose_matches", "status", "reason"),
    [
        (False, "mailbox", True, "unverified", "prior_terminal_release_required"),
        (True, "bank", True, "unverified", "next_leg_does_not_match_transfer"),
        (True, "mailbox", False, "unverified", "pose_outside_next_start_gate"),
        (True, "mailbox", True, "replay_start_match", "verified_next_start_geometry"),
    ],
)
def test_distinct_route_transfer_reuses_the_prior_release_and_next_start_gate(
    monkeypatch, released, next_start, pose_matches, status, reason,
):
    prior = {
        "outcome": "endpoint_failure",
        "route": {"from": "auction_house", "to": "mailbox", "plan_sha256": "old"},
        "terminal_release": {"confirmed": released, "method": "terminal_receipt"},
    }
    binding = route_transfer.bridge.CollisionRoundtripBinding(
        plan_sha256="new", return_plan_sha256="return",
        outbound={"destination": {"id": "merchant"}}, returning={}, station_start=next_start,
    )
    monkeypatch.setattr(route_transfer.route_recovery, "recommend_route_recovery", lambda **_: prior)
    monkeypatch.setattr(
        route_transfer.bridge, "validate_collision_roundtrip_proof_manifest", lambda *_: binding,
    )
    monkeypatch.setattr(
        route_transfer.go_station, "station_distance", lambda *_: 0.9786 if pose_matches else None,
    )
    monkeypatch.setattr(route_transfer.go_station, "station_details", lambda _: ({}, {"join_radius_yards": 1.25}))
    calls = []

    def observe():
        calls.append(True)
        return route_transfer.go_station.StationPose(1453, 0, False, 646882, 739958)

    result = route_transfer.check_transfer("runner trace", Path("plan"), Path("proof"), observe, replay=True)
    assert result["status"] == status
    assert result["reason_code"] == reason
    assert result["movement_authorized"] is False
    assert bool(calls) is (released and next_start == "mailbox")
    if status == "replay_start_match":
        assert result["distance_yards"] == 0.979
        assert result["next_route"] == {"from": "mailbox", "to": "merchant", "plan_sha256": "new"}
