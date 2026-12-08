"""Check the start of a distinct prepared route after a signed endpoint stop."""

import argparse
from collections.abc import Callable
import json
from pathlib import Path
import subprocess

from navigation import go_station, route_recovery
from navigation import qwen_ghost_bridge_supervisor as bridge
from navigation.locomote_destination import DestinationLocomotionError


def check_transfer(
    events: str, plan: Path, proof: Path,
    observe_pose: Callable[[], go_station.StationPose | None], *,
    replay: bool = False,
) -> dict:
    """Validate the prior release and the next leg's signed start gate."""
    result = {
        "schema": "wowquant.route_transfer.v1", "status": "unverified",
        "movement_authorized": False,
    }
    prior = route_recovery.recommend_route_recovery(events=events)
    release = prior.get("terminal_release") or {}
    if release.get("confirmed") is not True or release.get("method") != "terminal_receipt":
        return {**result, "reason_code": "prior_terminal_release_required"}
    if prior.get("outcome") != "endpoint_failure":
        return {**result, "reason_code": "transfer_requires_endpoint_stop"}

    binding = bridge.validate_collision_roundtrip_proof_manifest(proof, plan)
    source = binding.station_start
    destination = binding.outbound["destination"]["id"]
    prior_route = prior.get("route") or {}
    if (
        not source or source != prior_route.get("to") or not destination
        or destination == source or binding.plan_sha256 == prior_route.get("plan_sha256")
    ):
        return {**result, "reason_code": "next_leg_does_not_match_transfer"}

    pose = observe_pose()
    if pose is None:
        return {**result, "reason_code": "stationary_pose_required"}
    leg = go_station.CachedLeg(proof.parent, plan, proof, binding)
    distance = go_station.station_distance(pose, leg)
    if distance is None:
        return {**result, "reason_code": "pose_outside_next_start_gate"}
    _, station = go_station.station_details(leg)
    return {
        **result,
        "status": "replay_start_match" if replay else "fresh_start_match",
        "reason_code": "verified_next_start_geometry",
        "prior_route": prior_route,
        "next_route": {"from": source, "to": destination, "plan_sha256": binding.plan_sha256},
        "distance_yards": round(distance, 3),
        "join_radius_yards": station["join_radius_yards"],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-trace", type=Path, required=True)
    parser.add_argument("--next-plan", type=Path, required=True)
    parser.add_argument("--next-proof", type=Path, required=True)
    parser.add_argument("--replay-telemetry", type=Path, help="Use archived telemetry to test a past stop")
    args = parser.parse_args(argv)

    def observe_pose():
        if args.replay_telemetry is not None:
            return go_station.stationary_pose(args.replay_telemetry.read_text())
        return go_station.observe_station_pose(go_station.select_locomotion_bin(None))

    try:
        result = check_transfer(
            args.prior_trace.read_text(), args.next_plan, args.next_proof, observe_pose,
            replay=args.replay_telemetry is not None,
        )
    except (OSError, ValueError, KeyError, bridge.SupervisorError,
            DestinationLocomotionError, subprocess.SubprocessError) as exc:
        result = {
            "schema": "wowquant.route_transfer.v1", "status": "unverified",
            "movement_authorized": False, "reason_code": "transfer_evidence_unavailable",
            "detail": str(exc)[:240],
        }
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
