"""Prepare a new signed leg after a route stop or station start refusal."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

from navigation import go_station, route_recovery
from navigation import qwen_ghost_bridge_supervisor as bridge
from navigation.build_provisional_plan import atomic_json
from navigation.build_station_routes import MESH_OPTIONS, ROOT, digest, read_json
from navigation.locomote_destination import DestinationLocomotionError
from wowquant.strict_json import strict_json_loads


PREPARED_GEOMETRY = ROOT / "data/locomotion-releases/mailbox-prepared-geometry-20261204-v1"


def detour_path(trajectory, mesh, start, goal):
    args = [str(trajectory), str(mesh), *map(str, (start[0], start[2], goal[0], goal[2])),
            *MESH_OPTIONS, "--infer-component", "true", "--goal-height", str(goal[1])]
    if start[1] is not None:
        args.extend(["--start-height", str(start[1])])
    result = subprocess.run(args, capture_output=True, text=True, check=True, timeout=30)
    detour = strict_json_loads(result.stdout)
    points = detour.get("path")
    if (detour.get("shadow_only") is not True or detour.get("component_candidate_pairs") != 1
            or detour.get("closest_reached") is not None or not points or len(points) < 2):
        raise ValueError("The stopped pose and destination need a unique connected path")
    for point, target in ((points[0], start), (points[-1], goal)):
        if (math.hypot(point[0] - target[0], point[2] - target[2]) >= 0.002
                or (target[1] is not None and abs(point[1] - target[1]) > 0.0001)):
            raise ValueError("The Detour path did not reach the pinned endpoint support")
    return detour


def verify_prepared_tile(trajectory, mesh, tile, width, height, path):
    start, after, end = path[0], path[1], path[-1]
    distance = math.hypot(after[0] - start[0], after[2] - start[2])
    fraction = min(1, 2 / distance) if distance else 0
    ix, iz = (start[i] + fraction * (after[i] - start[i]) for i in (0, 2))
    commands = (f"seed 1 {start[0]} {start[2]} {start[1]}\n"
                f"inspect 2 1 {ix} {iz}\n"
                f"plan_to 3 1 {end[0]} {end[1]} {end[2]}\n")
    qx, qz = (length / (2 * go_station.Q20_MAXIMUM) + 0.001 for length in (height, width))
    result = subprocess.run([
        str(trajectory), str(mesh), "--trajectory-stream", *MESH_OPTIONS,
        "--quantization-x", str(qx), "--quantization-z", str(qz),
        "--observation-drift-yards", "0.025", "--prepared-tile", str(tile),
    ], input=commands, capture_output=True, text=True, check=True, timeout=15)
    rows = [strict_json_loads(line) for line in result.stdout.splitlines() if line.strip()]
    checks = [row.get("trajectory_result") for row in rows[1:]]
    if not rows or rows[0].get("ready") is not True or checks != [
        "pose_seeded", "connected_inspection", "route_planned",
    ]:
        raise ValueError("The released prepared tile could not validate the continuation")
    return checks


def build_leg(output, manifest, indoor, detour, source, target, label):
    stem = f"{source}-to-{target}"
    path, route, plan = (output / f"{stem}-{suffix}.json" for suffix in ("detour", "route", "plan"))
    atomic_json(path, detour)
    assignments = Path(manifest["indoor_proof"]).parent / "uimapassignment.db2"
    subprocess.run([
        sys.executable, "-m", "navigation.build_collision_shadow_route", "--path", str(path),
        "--assignments", str(assignments), "--collision", indoor["collision_mesh"],
        "--collision-metadata", indoor["collision_metadata"], "--output", str(route),
        "--map", str(indoor["anchor"]["uiMapID"]),
    ], check=True, cwd=ROOT, capture_output=True, timeout=15)
    subprocess.run([
        sys.executable, "-m", "navigation.build_provisional_plan", "--source", str(route),
        "--geometry-from-plan", manifest["anchor_plan"], "--from", "0",
        "--to", str(len(read_json(route)["waypoints"]) - 1), "--output", str(plan),
        "--destination-input", label, "--destination-id", target, "--start-station", source,
        "--destination-station", target, "--reason", "Continuation from authenticated stationary stop",
    ], check=True, cwd=ROOT, capture_output=True, timeout=15)
    return plan


def prepare(trace, prior_plan, prior_proof, output, observe_pose, *, expected_destination=None):
    events = route_recovery.parse_runner_events(trace.read_text())
    recovery = route_recovery.recommend_route_recovery(events=events)
    release = recovery["terminal_release"]
    terminal = [event for event in events if event["event"] == "collision_roundtrip_attempt_finished"]
    capture_timeout_stop = (
        recovery["outcome"] == "stale_telemetry" and route_recovery.is_capture_timeout_stop(events)
    )
    if ((recovery["outcome"] not in {"continuity_failure", "endpoint_failure"} and not capture_timeout_stop)
            or release["confirmed"] is not True
            or release["method"] != "terminal_receipt" or len(terminal) != 1
            or terminal[0].get("outcome") != "failed"
            or type(terminal[0].get("finished_at_epoch_ms")) is not int
            or not isinstance(terminal[0].get("plan"), str) or not Path(terminal[0]["plan"]).is_absolute()):
        raise ValueError("A signed continuity stop for the supplied route is required")

    logged_plan = Path(terminal[0]["plan"])
    if prior_plan is not None and logged_plan.resolve() != prior_plan.resolve():
        raise ValueError("A signed continuity stop for the supplied route is required")
    prior_plan = logged_plan
    logged_proof = terminal[0].get("collision_roundtrip_proof")
    if logged_proof is not None and (not isinstance(logged_proof, str) or not Path(logged_proof).is_absolute()):
        raise ValueError("A signed continuity stop for the supplied proof is required")
    if prior_proof is None:
        if logged_proof is not None:
            prior_proof = Path(logged_proof)
        else:
            if not prior_plan.name.endswith("-plan.json"):
                raise ValueError("Supply the failed route's proof with --prior-proof")
            prior_proof = prior_plan.with_name(prior_plan.name.removesuffix("-plan.json") + "-proof.json")
    prior_proof = prior_proof.absolute()
    if logged_proof is not None and Path(logged_proof).resolve() != prior_proof.resolve():
        raise ValueError("A signed continuity stop for the supplied proof is required")

    binding = bridge.validate_collision_roundtrip_proof_manifest(prior_proof, prior_plan)
    destination = binding.outbound["destination"]
    target = destination["id"]
    if expected_destination is not None and target != expected_destination:
        raise ValueError("The signed prior route has a different destination")
    mailbox_recovery_starts = {
        "auction_house",
        "auction_house_route_start",
        "mailbox_route_stop",
        "thurman_mullby",
        "merchant_route_stop",
    }
    auction_house_recovery_starts = {
        "mailbox",
        "mailbox_route_start",
    }
    allows_endpoint = target == "thurman_mullby" or (
        target == "mailbox" and binding.station_start in mailbox_recovery_starts
    ) or (
        target == "auction_house" and binding.station_start in auction_house_recovery_starts
    )
    supported_target = (
        target in {"mailbox", "thurman_mullby"}
        or (target == "auction_house" and binding.station_start in auction_house_recovery_starts)
    )
    if (not binding.permits_long_station_turns or not binding.outbound_only
            or not supported_target
            or (recovery["outcome"] == "endpoint_failure" and not allows_endpoint)):
        raise ValueError("The failed route must be a verified outbound mailbox or Thurman Mullby leg")
    manifest = read_json(prior_proof)
    if "prepared_trajectory_tile" not in manifest or "resume" in manifest:
        raise ValueError("The released mailbox proof must pin its prepared tile")
    indoor = read_json(Path(manifest["indoor_proof"]))
    anchor = indoor["anchor"]
    pose = observe_pose()
    requires_outdoor = target == "mailbox" and binding.station_start not in mailbox_recovery_starts
    if pose is None or (requires_outdoor and pose.indoors) or (pose.map_id, pose.instance_id) != (
        anchor["uiMapID"], anchor["physicalMapID"],
    ):
        raise ValueError("Two matching authenticated outdoor stop samples are required" if requires_outdoor
                         else "Two matching authenticated stop samples in the pinned map are required")
    if target == "mailbox":
        origin = "mailbox_route_stop"
    elif target == "thurman_mullby":
        origin = "merchant_route_stop"
    else:
        origin = "mailbox_route_start"
    result = build_current_leg(output, binding, manifest, indoor, pose, origin)
    return {**result, "prior_finished_at_ms": terminal[0]["finished_at_epoch_ms"]}


def start_refusal(events, expected_destination=None):
    if len(events) != 2:
        return None
    start, refused = events
    pair = start.get("from"), start.get("to")
    if any(not isinstance(station, str) for station in pair):
        return None
    launch, finished = start.get("started_at_epoch_ms"), refused.get("finished_at_epoch_ms")
    if (start["event"] != "station_route_started" or refused["event"] != "station_route_error"
            or refused.get("reason_code") != "station_start_outside_cache"
            or refused.get("actuation_started") is not False or pair not in go_station.START_RECOVERY_ROUTES
            or pair != (refused.get("from"), refused.get("to"))
            or (expected_destination is not None and expected_destination != pair[1])
            or type(launch) is not int or type(finished) is not int or not 0 < launch <= finished):
        return None
    return start, refused


def prepare_start(trace, output, observe_pose, *, expected_destination):
    events = route_recovery.parse_runner_events(trace.read_text())
    return prepare_start_events(events, output, observe_pose, expected_destination=expected_destination)


def prepare_start_events(events, output, observe_pose, *, expected_destination):
    refusal = start_refusal(events, expected_destination)
    if refusal is None:
        raise ValueError("The trace must show a cached-start refusal before any actuation")
    start, event = refusal
    source, target = event["from"], event["to"]
    plan, proof = (Path(event[key]) for key in ("plan", "proof"))
    binding = bridge.validate_collision_roundtrip_proof_manifest(proof, plan)
    manifest = read_json(proof)
    if (binding.plan_sha256 != event["plan_sha256"] or binding.station_start != source
            or binding.outbound["destination"]["id"] != target or not binding.permits_long_station_turns
            or not binding.outbound_only or "resume" in manifest):
        raise ValueError("The refusal must identify the verified prepared route for the requested stations")
    indoor = read_json(Path(manifest["indoor_proof"]))
    anchor = indoor["anchor"]
    pose = observe_pose()
    if (pose is None or vars(pose) != event["pose"] or (pose.map_id, pose.instance_id) != (
            anchor["uiMapID"], anchor["physicalMapID"],) or
            pose.indoors != (manifest["station_start"]["environment"] == "indoors")):
        raise ValueError("A fresh authenticated pose must match the refused start and its environment")
    if "prepared_trajectory_tile" not in manifest:
        geometry_proof = PREPARED_GEOMETRY / "mailbox-to-auction_house-proof.json"
        geometry_plan = PREPARED_GEOMETRY / "mailbox-to-auction_house-plan.json"
        bridge.validate_collision_roundtrip_proof_manifest(geometry_proof, geometry_plan)
        geometry = read_json(geometry_proof)
        tile = geometry["prepared_trajectory_tile"]
        if tile["collision_sha256"] != indoor["collision_sha256"]:
            raise ValueError("The released prepared tile uses a different collision mesh")
        manifest.update({key: geometry[key] for key in (
            "trajectory_executable", "trajectory_executable_sha256", "prepared_trajectory_tile",
            "station_grounded_coast", "unserved_renewal_recovery",
        ) if key in geometry})
    result = build_current_leg(output, binding, manifest, indoor, pose, f"{source}_route_start")
    return {**result, "prior_refused_start_at_ms": start["started_at_epoch_ms"]}


def cache_recovered_station_start(prepared, *, source, destination, cache_root=None):
    """Persist a verified start-recovery route under its canonical station pair."""
    if (source, destination) not in go_station.START_RECOVERY_ROUTES:
        return None
    plan_raw, proof_raw = prepared.get("plan"), prepared.get("proof")
    if not isinstance(plan_raw, str) or not isinstance(proof_raw, str):
        return None
    plan_path, proof_path = Path(plan_raw), Path(proof_raw)
    if not plan_path.is_file() or not proof_path.is_file():
        return None
    temp_proof = read_json(proof_path)
    temp_ret_raw = temp_proof.get("return_plan")
    if not isinstance(temp_ret_raw, str) or not Path(temp_ret_raw).is_file():
        return None
    station_start = temp_proof.get("station_start")
    if not isinstance(station_start, dict) or station_start.get("environment") not in ("indoors", "outdoors"):
        return None
    outbound_plan = dict(read_json(plan_path))
    if (outbound_plan.get("destination") or {}).get("id") != destination:
        return None
    return_plan = dict(read_json(Path(temp_ret_raw)))
    source_dest = dict(return_plan.get("destination") or {})
    source_label = (go_station.STATION_INTERACTIONS.get(source) or {}).get("name") or source.replace("_", " ").title()
    outbound_plan["native_route"] = {"start_station": source, "destination_station": destination}
    return_plan["native_route"] = {"start_station": destination, "destination_station": source}
    return_plan["destination"] = {
        **source_dest, "input": source_label, "id": source, "station": source,
    }
    environment = station_start["environment"]
    join_radius_yards = 2.0 if source == "auction_house" and environment == "indoors" else 1.25
    return go_station.persist_station_start_cache(
        source=source,
        destination=destination,
        outbound_plan=outbound_plan,
        return_plan=return_plan,
        source_manifest=temp_proof,
        environment=environment,
        join_radius_yards=join_radius_yards,
        cache_root=cache_root,
    )


def build_current_leg(output, binding, manifest, indoor, pose, origin):
    anchor = indoor["anchor"]
    destination = binding.outbound["destination"]
    target = destination["id"]

    width = anchor["westYards"] - anchor["eastYards"]
    height = anchor["northYards"] - anchor["southYards"]
    maximum = go_station.Q20_MAXIMUM
    start = (anchor["northYards"] - pose.y / maximum * height,
             None, pose.x / maximum * width - anchor["westYards"])
    end = binding.outbound["path"]["points"][-1]
    goal = (anchor["northYards"] - end["y"] * height,
            end["z"], end["x"] * width - anchor["westYards"])
    if math.hypot(goal[0] - start[0], goal[2] - start[2]) <= 0.85:
        raise ValueError("The stopped pose is already within the 0.85-yard destination arrival circle")
    trajectory = Path(manifest["trajectory_executable"])
    mesh = Path(indoor["collision_mesh"])
    forward = detour_path(trajectory, mesh, start, goal)
    reverse = detour_path(trajectory, mesh, forward["path"][-1], forward["path"][0])
    checks = verify_prepared_tile(trajectory, mesh, manifest["prepared_trajectory_tile"]["path"],
                                  width, height, forward["path"])

    output = output.resolve()
    output.mkdir(mode=0o700)
    plan = build_leg(output, manifest, indoor, forward, origin, target, destination["input"])
    return_plan = build_leg(output, manifest, indoor, reverse, target, origin, "Verified route stop")
    proof = output / f"{origin}-to-{target}-proof.json"
    for canonical_flag in (
        "auction_departure_stair_coast",
        "mailbox_alternate_terminal_q20",
        "mailbox_landing_recovery",
        "mailbox_signed_floor_rejoin",
        "replan_via_index",
    ):
        manifest.pop(canonical_flag, None)
    if manifest.get("grounded_coast") is True:
        manifest.setdefault("station_grounded_coast", True)
        manifest.setdefault("unserved_renewal_recovery", True)
    manifest.update(plan_sha256=digest(plan), return_plan=str(return_plan),
                    return_plan_sha256=digest(return_plan), station_start={
                        "id": origin, "environment": "indoors" if pose.indoors else "outdoors",
                        "join_radius_yards": 1.25,
                    })
    atomic_json(proof, manifest)
    new_binding = bridge.validate_collision_roundtrip_proof_manifest(proof, plan)
    distance = go_station.station_distance(pose, go_station.CachedLeg(output, plan, proof, new_binding))
    if distance is None:
        raise ValueError("The observed position is outside the new leg's start gate")
    catalog = output / "catalog.json"
    atomic_json(catalog, {"schema": "wowquant.station_routes.v1", "routes": [{
        "from": origin, "to": target, "plan": plan.name, "proof": proof.name,
    }]})
    return {
        "plan": str(plan), "proof": str(proof), "catalog": str(catalog), "plan_sha256": new_binding.plan_sha256,
        "source": origin, "destination": target, "prepared_tile_checks": checks,
        "prior_plan_sha256": binding.plan_sha256,
        "start_q20": [pose.x, pose.y], "start_distance_yards": round(distance, 6),
        "path_yards": round(new_binding.outbound["path"]["total_yards"], 3),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prior-trace", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prior-plan", type=Path, help="Require the original trace to match this plan")
    parser.add_argument("--prior-proof", type=Path, help="Override the original plan's adjacent proof")
    parser.add_argument("--replay-telemetry", type=Path, help="Replay archived stop samples")
    parser.add_argument("--start-refusal", action="store_true", help="Recover a cached start refused before movement")
    parser.add_argument("--destination", choices=("auction_house", "mailbox", "thurman_mullby"),
                        help="Require the signed prior route to match this destination")
    args = parser.parse_args(argv)
    if args.start_refusal and (args.prior_plan or args.prior_proof):
        parser.error("Start recovery uses the plan and proof from the refusal receipt")
    receipt = {"schema": "wowquant.route_continuation.v1", "movement_authorized": False}

    def observe_pose():
        if args.replay_telemetry is not None:
            return go_station.stationary_pose(args.replay_telemetry.read_text())
        return go_station.observe_station_pose(go_station.select_locomotion_bin(None))

    try:
        if args.start_refusal:
            prepared = prepare_start(args.prior_trace, args.output_dir, observe_pose,
                                     expected_destination=args.destination)
            if args.replay_telemetry is None and isinstance(prepared.get("source"), str):
                recovered_source = prepared["source"].removesuffix("_route_start")
                if (recovered_source, prepared.get("destination")) in go_station.START_RECOVERY_ROUTES:
                    try:
                        cache_recovered_station_start(
                            prepared, source=recovered_source, destination=prepared["destination"],
                        )
                    except (OSError, ValueError, KeyError, TypeError, bridge.SupervisorError):
                        pass
        else:
            prepared = prepare(args.prior_trace, args.prior_plan, args.prior_proof, args.output_dir, observe_pose,
                               expected_destination=args.destination)
        status = "replay_prepared" if args.replay_telemetry is not None else "continuation_prepared"
        receipt.update(status=status, **prepared)
        if args.replay_telemetry is None:
            receipt["navigate_argv"] = [
                "./wowq", "navigate", prepared["source"], prepared["destination"], "--cache", prepared["catalog"],
            ]
    except (OSError, ValueError, KeyError, TypeError, bridge.SupervisorError,
            DestinationLocomotionError, subprocess.SubprocessError) as exc:
        receipt.update(status="continuation_unavailable", reason=str(exc)[:240])
    print(json.dumps(receipt, allow_nan=False))


if __name__ == "__main__":
    main()
