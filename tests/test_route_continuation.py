import json

import pytest

from wowquant import route_continuation


@pytest.mark.parametrize("released, log_plan, target, reason", [
    (False, "plan.json", None, "signed continuity stop"),
    (True, "some-other-plan.json", None, "signed continuity stop"),
    (True, "plan.json", None, "matching authenticated outdoor stop samples"),
    (True, "plan.json", "thurman_mullby", "different destination"),
])
def test_continuation_refuses_an_unrelated_run_or_unverified_stop(
    tmp_path, monkeypatch, released, log_plan, target, reason,
):
    trace = tmp_path / "route.jsonl"
    trace.write_text("\n".join(json.dumps(event) for event in [
        {"event": "collision_roundtrip_shutdown_finished",
         "actuator_release_method": "terminal_receipt" if released else "unknown"},
        {"event": "qwen_ghost_supervisor_error",
         "error": "Collision roundtrip: lost local route continuity toward mailbox"},
        {"event": "collision_roundtrip_attempt_finished", "outcome": "failed",
         "finished_at_epoch_ms": 1796571345859, "plan": str(tmp_path / log_plan)},
    ]))
    proof = tmp_path / "proof.json"
    proof.write_text(json.dumps({"prepared_trajectory_tile": {}, "indoor_proof": str(tmp_path / "indoor.json")}))
    (tmp_path / "indoor.json").write_text(json.dumps({"anchor": {"uiMapID": 1453, "physicalMapID": 0}}))
    binding = route_continuation.bridge.CollisionRoundtripBinding(
        "out", "return", {"destination": {"id": "mailbox"}}, {},
        position_encoding="environment_q20", outbound_only=True,
        station_start="bank", advisory_inspection=True,
    )
    monkeypatch.setattr(route_continuation.bridge, "validate_collision_roundtrip_proof_manifest", lambda *_: binding)
    output = tmp_path / "new-route"
    with pytest.raises(ValueError, match=reason):
        route_continuation.prepare(
            trace, tmp_path / "plan.json", proof, output, lambda: None, expected_destination=target,
        )
    assert not output.exists()


def test_only_live_preparation_provides_the_guarded_dispatch_command(tmp_path, monkeypatch, capsys):
    catalog = tmp_path / "catalog.json"
    monkeypatch.setattr(route_continuation, "prepare", lambda *args, **kwargs: {
        "source": "mailbox_route_stop", "destination": "mailbox", "catalog": str(catalog),
    })
    argv = ["--prior-trace", str(tmp_path / "trace.jsonl"), "--output-dir", str(tmp_path)]
    route_continuation.main(argv)
    live = json.loads(capsys.readouterr().out)
    assert live["status"] == "continuation_prepared"
    assert live["movement_authorized"] is False
    assert live["navigate_argv"] == [
        "./wowq", "navigate", "mailbox_route_stop", "mailbox", "--cache", str(catalog),
    ]

    route_continuation.main([*argv, "--replay-telemetry", str(tmp_path / "archived.jsonl")])
    replay = json.loads(capsys.readouterr().out)
    assert replay["status"] == "replay_prepared"
    assert replay["movement_authorized"] is False
    assert "navigate_argv" not in replay


def test_refused_start_requires_fresh_matching_position(tmp_path, monkeypatch):
    trace = tmp_path / "trip.jsonl"
    proof = tmp_path / "proof.json"
    manifest = {"prepared_trajectory_tile": {}, "indoor_proof": str(tmp_path / "indoor.json"),
                "station_start": {"environment": "outdoors"}}
    proof.write_text(json.dumps(manifest))
    (tmp_path / "indoor.json").write_text(json.dumps({"anchor": {"uiMapID": 1453, "physicalMapID": 0}}))
    pose = route_continuation.go_station.StationPose(1453, 0, False, 648054, 736203)
    trace.write_text("\n".join(map(json.dumps, [
        {"event": "station_route_started", "from": "mailbox", "to": "auction_house",
         "started_at_epoch_ms": 100_000},
        {"event": "station_route_error", "from": "mailbox", "to": "auction_house",
         "reason_code": "station_start_outside_cache", "actuation_started": False, "finished_at_epoch_ms": 100_100,
         "proof": str(proof), "plan": str(tmp_path / "plan.json"), "plan_sha256": "out", "pose": vars(pose)},
    ])))
    binding = route_continuation.bridge.CollisionRoundtripBinding(
        "out", "return", {"destination": {"id": "auction_house"}}, {},
        position_encoding="environment_q20", outbound_only=True,
        station_start="mailbox", advisory_inspection=True,
    )
    monkeypatch.setattr(route_continuation.bridge, "validate_collision_roundtrip_proof_manifest", lambda *_: binding)
    output = tmp_path / "recovery"
    misplaced = route_continuation.go_station.StationPose(1453, 0, False, 650000, 736203)
    with pytest.raises(ValueError, match="fresh authenticated pose"):
        route_continuation.prepare_start(trace, output, lambda: misplaced, expected_destination="auction_house")
    assert not output.exists()


@pytest.mark.parametrize("station_start", [
    "auction_house_route_start",
    "mailbox_route_stop",
    "auction_house",
])
def test_continuation_supports_indoor_endpoint_failure_from_auction_house_legs(
    tmp_path, monkeypatch, station_start,
):
    trace = tmp_path / "ironbar-mail-recovery.jsonl"
    plan = tmp_path / "route-plan.json"
    proof = tmp_path / "route-proof.json"
    indoor = tmp_path / "indoor.json"
    plan.write_text("{}")
    indoor.write_text(json.dumps({"anchor": {"uiMapID": 1453, "physicalMapID": 0}}))
    proof.write_text(json.dumps({
        "prepared_trajectory_tile": {},
        "indoor_proof": str(indoor),
        "grounded_coast": True,
    }))
    trace.write_text("\n".join(map(json.dumps, [
        {"event": "station_route_started", "from": station_start, "to": "mailbox",
         "started_at_epoch_ms": 1796650496683},
        {"event": "collision_roundtrip_shutdown_finished", "actuator_release_method": "terminal_receipt"},
        {"event": "qwen_ghost_supervisor_error",
         "error": "Collision roundtrip: live support advance observed_endpoint_outside_trajectory"},
        {"event": "collision_roundtrip_attempt_finished", "outcome": "failed",
         "finished_at_epoch_ms": 1796650519821, "plan": str(plan),
         "collision_roundtrip_proof": str(proof)},
    ])))
    binding = route_continuation.bridge.CollisionRoundtripBinding(
        "out", "return", {"destination": {"id": "mailbox"}}, {},
        position_encoding="environment_q20", outbound_only=True,
        station_start=station_start, advisory_inspection=True,
    )
    monkeypatch.setattr(route_continuation.bridge, "validate_collision_roundtrip_proof_manifest", lambda *_: binding)
    pose = route_continuation.go_station.StationPose(1453, 0, True, 644276, 733487)
    captured = {}

    def fake_build_leg(output, leg_binding, manifest, leg_indoor, leg_pose, origin):
        captured["origin"] = origin
        captured["indoors"] = leg_pose.indoors
        return {"source": origin, "destination": "mailbox"}

    monkeypatch.setattr(route_continuation, "build_current_leg", fake_build_leg)
    result = route_continuation.prepare(
        trace, plan, proof, tmp_path / "continuation", lambda: pose, expected_destination="mailbox",
    )
    assert result["source"] == "mailbox_route_stop"
    assert result["prior_finished_at_ms"] == 1796650519821
    assert captured == {"origin": "mailbox_route_stop", "indoors": True}


def test_continuation_keeps_endpoint_and_outdoor_guards_for_non_recovery_mailbox_starts(tmp_path, monkeypatch):
    trace = tmp_path / "route.jsonl"
    plan = tmp_path / "route-plan.json"
    proof = tmp_path / "route-proof.json"
    indoor = tmp_path / "indoor.json"
    plan.write_text("{}")
    indoor.write_text(json.dumps({"anchor": {"uiMapID": 1453, "physicalMapID": 0}}))
    proof.write_text(json.dumps({"prepared_trajectory_tile": {}, "indoor_proof": str(indoor)}))
    binding = route_continuation.bridge.CollisionRoundtripBinding(
        "out", "return", {"destination": {"id": "mailbox"}}, {},
        position_encoding="environment_q20", outbound_only=True,
        station_start="bank", advisory_inspection=True,
    )
    monkeypatch.setattr(route_continuation.bridge, "validate_collision_roundtrip_proof_manifest", lambda *_: binding)

    trace.write_text("\n".join(map(json.dumps, [
        {"event": "collision_roundtrip_shutdown_finished", "actuator_release_method": "terminal_receipt"},
        {"event": "qwen_ghost_supervisor_error",
         "error": "Collision roundtrip: live support advance observed_endpoint_outside_trajectory"},
        {"event": "collision_roundtrip_attempt_finished", "outcome": "failed",
         "finished_at_epoch_ms": 1796650519821, "plan": str(plan)},
    ])))
    with pytest.raises(ValueError, match="verified outbound mailbox or Thurman Mullby leg"):
        route_continuation.prepare(trace, plan, proof, tmp_path / "err1", lambda: None)

    trace.write_text("\n".join(map(json.dumps, [
        {"event": "collision_roundtrip_shutdown_finished", "actuator_release_method": "terminal_receipt"},
        {"event": "qwen_ghost_supervisor_error",
         "error": "Collision roundtrip: lost local route continuity toward mailbox"},
        {"event": "collision_roundtrip_attempt_finished", "outcome": "failed",
         "finished_at_epoch_ms": 1796650519821, "plan": str(plan)},
    ])))
    indoor_pose = route_continuation.go_station.StationPose(1453, 0, True, 644276, 733487)
    with pytest.raises(ValueError, match="matching authenticated outdoor stop samples"):
        route_continuation.prepare(trace, plan, proof, tmp_path / "err2", lambda: indoor_pose)


@pytest.mark.parametrize("station_start", ["thurman_mullby", "merchant_route_stop"])
@pytest.mark.parametrize("indoors", [True, False])
def test_continuation_supports_thurman_mullby_endpoint_failure_to_mailbox(
    tmp_path, monkeypatch, station_start, indoors,
):
    trace = tmp_path / "thurman-mail.jsonl"
    plan = tmp_path / "thurman_mullby-to-mailbox-plan.json"
    proof = tmp_path / "thurman_mullby-to-mailbox-proof.json"
    indoor = tmp_path / "indoor.json"
    plan.write_text("{}")
    indoor.write_text(json.dumps({"anchor": {"uiMapID": 1453, "physicalMapID": 0}}))
    proof.write_text(json.dumps({
        "prepared_trajectory_tile": {},
        "indoor_proof": str(indoor),
        "grounded_coast": True,
    }))
    trace.write_text("\n".join(map(json.dumps, [
        {"event": "station_route_started", "from": station_start, "to": "mailbox",
         "started_at_epoch_ms": 1796657010835},
        {"event": "collision_roundtrip_shutdown_finished", "actuator_release_method": "terminal_receipt"},
        {"event": "qwen_ghost_supervisor_error",
         "error": "Collision roundtrip: stop-coast support observed_endpoint_outside_trajectory"},
        {"event": "collision_roundtrip_attempt_finished", "outcome": "failed",
         "finished_at_epoch_ms": 1796657035121, "plan": str(plan),
         "collision_roundtrip_proof": str(proof)},
    ])))
    binding = route_continuation.bridge.CollisionRoundtripBinding(
        "out", "return", {"destination": {"id": "mailbox"}}, {},
        position_encoding="environment_q20", outbound_only=True,
        station_start=station_start, advisory_inspection=True,
    )
    monkeypatch.setattr(route_continuation.bridge, "validate_collision_roundtrip_proof_manifest", lambda *_: binding)
    with pytest.raises(ValueError, match="matching authenticated stop samples in the pinned map"):
        route_continuation.prepare(
            trace, plan, proof, tmp_path / "missing-pose", lambda: None, expected_destination="mailbox",
        )

    pose = route_continuation.go_station.StationPose(1453, 0, indoors, 641517, 721857)
    captured = {}

    def fake_build_leg(output, leg_binding, manifest, leg_indoor, leg_pose, origin):
        captured["origin"] = origin
        captured["indoors"] = leg_pose.indoors
        return {"source": origin, "destination": "mailbox"}

    monkeypatch.setattr(route_continuation, "build_current_leg", fake_build_leg)
    result = route_continuation.prepare(
        trace, plan, proof, tmp_path / "continuation", lambda: pose, expected_destination="mailbox",
    )
    assert result["source"] == "mailbox_route_stop"
    assert result["prior_finished_at_ms"] == 1796657035121
    assert captured == {"origin": "mailbox_route_stop", "indoors": indoors}


def test_prepare_start_and_build_current_leg_propagate_station_grounded_coast(tmp_path, monkeypatch):
    anchor = {"uiMapID": 1453, "physicalMapID": 0, "northYards": -8800.0, "southYards": -8860.0,
              "eastYards": -700.0, "westYards": -640.0}
    indoor = tmp_path / "indoor.json"
    indoor.write_text(json.dumps({
        "anchor": anchor, "collision_mesh": str(tmp_path / "mesh.bin"), "collision_sha256": "mesh-sha",
    }))
    proof = tmp_path / "auction_house-to-mailbox-proof.json"
    plan = tmp_path / "auction_house-to-mailbox-plan.json"
    geom_proof = tmp_path / "geom-proof.json"
    geom_plan = tmp_path / "geom-plan.json"
    plan.write_text("{}")
    geom_plan.write_text("{}")
    proof.write_text(json.dumps({
        "indoor_proof": str(indoor),
        "anchor_plan": str(tmp_path / "anchor.json"),
        "grounded_coast": True,
        "station_start": {"id": "auction_house", "environment": "indoors"},
    }))
    geom_proof.write_text(json.dumps({
        "trajectory_executable": "/bin/trajectory",
        "trajectory_executable_sha256": "traj-sha",
        "prepared_trajectory_tile": {"path": "/tmp/tile.detour", "collision_sha256": "mesh-sha"},
        "station_grounded_coast": True,
        "unserved_renewal_recovery": True,
    }))
    geometry_dir = tmp_path / "geom"
    geometry_dir.mkdir()
    (geometry_dir / "mailbox-to-auction_house-proof.json").write_text(geom_proof.read_text())
    (geometry_dir / "mailbox-to-auction_house-plan.json").write_text(geom_plan.read_text())
    monkeypatch.setattr(route_continuation, "PREPARED_GEOMETRY", geometry_dir)

    pose = route_continuation.go_station.StationPose(1453, 0, True, 640000, 730000)
    events = [
        {"event": "station_route_started", "from": "auction_house", "to": "mailbox", "started_at_epoch_ms": 100_000},
        {"event": "station_route_error", "from": "auction_house", "to": "mailbox",
         "reason_code": "station_start_outside_cache", "actuation_started": False, "finished_at_epoch_ms": 100_100,
         "proof": str(proof), "plan": str(plan), "plan_sha256": "out", "pose": vars(pose)},
    ]
    binding = route_continuation.bridge.CollisionRoundtripBinding(
        "out", "return", {"destination": {"id": "mailbox", "input": "Mailbox"},
                          "path": {"points": [{"x": 0.5, "y": 0.5, "z": 95.5}], "total_yards": 20.0}}, {},
        position_encoding="environment_q20", outbound_only=True,
        station_start="auction_house", advisory_inspection=True,
    )
    monkeypatch.setattr(route_continuation.bridge, "validate_collision_roundtrip_proof_manifest", lambda *_: binding)
    captured = {}

    def fake_build_leg(output, leg_binding, manifest, leg_indoor, leg_pose, origin):
        captured["manifest"] = dict(manifest)
        return {"source": origin, "destination": "mailbox"}

    monkeypatch.setattr(route_continuation, "build_current_leg", fake_build_leg)
    route_continuation.prepare_start_events(events, tmp_path / "start-out", lambda: pose, expected_destination="mailbox")
    assert captured["manifest"]["station_grounded_coast"] is True
    assert captured["manifest"]["unserved_renewal_recovery"] is True

    monkeypatch.undo()
    monkeypatch.setattr(route_continuation.bridge, "validate_collision_roundtrip_proof_manifest", lambda *_: binding)
    monkeypatch.setattr(route_continuation, "detour_path", lambda *_args: {
        "path": [[-8830.0, 95.5, -670.0], [-8820.0, 95.5, -665.0]],
    })
    monkeypatch.setattr(route_continuation, "verify_prepared_tile", lambda *_args: [
        "pose_seeded", "connected_inspection", "route_planned",
    ])

    def stub_leg(output, _manifest, _indoor, _detour, source, target, _label):
        leg_file = output / f"{source}-to-{target}-plan.json"
        leg_file.write_text("{}")
        return leg_file

    monkeypatch.setattr(route_continuation, "build_leg", stub_leg)
    monkeypatch.setattr(route_continuation.go_station, "station_distance", lambda *_: 0.0)
    manifest = {
        "indoor_proof": str(indoor),
        "anchor_plan": str(tmp_path / "anchor.json"),
        "trajectory_executable": "/bin/trajectory",
        "prepared_trajectory_tile": {"path": "/tmp/tile.detour", "collision_sha256": "mesh-sha"},
        "grounded_coast": True,
        "auction_departure_stair_coast": True,
    }
    built = route_continuation.build_current_leg(
        tmp_path / "built", binding, manifest, json.loads(indoor.read_text()), pose, "auction_house_route_start",
    )
    written = json.loads((tmp_path / "built/auction_house_route_start-to-mailbox-proof.json").read_text())
    assert written["station_grounded_coast"] is True
    assert written["unserved_renewal_recovery"] is True
    assert "auction_departure_stair_coast" not in written
    assert built["source"] == "auction_house_route_start"


def test_prepare_allows_short_outdoor_mailbox_continuation_and_rejects_within_arrival_radius(tmp_path, monkeypatch):
    anchor = {"uiMapID": 1453, "physicalMapID": 0, "northYards": -8800.0, "southYards": -8860.0,
              "eastYards": -700.0, "westYards": -640.0}
    indoor = tmp_path / "indoor.json"
    indoor.write_text(json.dumps({
        "anchor": anchor, "collision_mesh": str(tmp_path / "mesh.bin"), "collision_sha256": "mesh-sha",
    }))
    proof = tmp_path / "auction_house_route_start-to-mailbox-proof.json"
    plan = tmp_path / "auction_house_route_start-to-mailbox-plan.json"
    geom_proof = tmp_path / "geom-proof.json"
    geom_plan = tmp_path / "geom-plan.json"
    trace = tmp_path / "proceeds-mail-run.jsonl"
    plan.write_text("{}")
    geom_plan.write_text("{}")
    proof.write_text(json.dumps({
        "indoor_proof": str(indoor),
        "anchor_plan": str(tmp_path / "anchor.json"),
        "trajectory_executable": "/bin/trajectory",
        "prepared_trajectory_tile": {"path": "/tmp/tile.detour", "collision_sha256": "mesh-sha"},
        "grounded_coast": True,
        "station_start": {"id": "auction_house_route_start", "environment": "outdoors"},
    }))
    geom_proof.write_text(json.dumps({
        "trajectory_executable": "/bin/trajectory",
        "trajectory_executable_sha256": "traj-sha",
        "prepared_trajectory_tile": {"path": "/tmp/tile.detour", "collision_sha256": "mesh-sha"},
        "station_grounded_coast": True,
        "unserved_renewal_recovery": True,
    }))
    geometry_dir = tmp_path / "geom"
    geometry_dir.mkdir()
    (geometry_dir / "mailbox-to-auction_house-proof.json").write_text(geom_proof.read_text())
    (geometry_dir / "mailbox-to-auction_house-plan.json").write_text(geom_plan.read_text())
    monkeypatch.setattr(route_continuation, "PREPARED_GEOMETRY", geometry_dir)

    trace.write_text("\n".join(map(json.dumps, [
        {"event": "station_route_started", "from": "auction_house_route_start", "to": "mailbox",
         "started_at_epoch_ms": 1796653323000},
        {"event": "collision_roundtrip_shutdown_finished", "actuator_release_method": "terminal_receipt"},
        {"event": "qwen_ghost_supervisor_error",
         "error": "Collision roundtrip: live support advance observed_endpoint_outside_trajectory"},
        {"event": "collision_roundtrip_attempt_finished", "outcome": "failed",
         "finished_at_epoch_ms": 1796653345000, "plan": str(plan),
         "collision_roundtrip_proof": str(proof)},
    ])))
    binding = route_continuation.bridge.CollisionRoundtripBinding(
        "out", "return", {"destination": {"id": "mailbox", "input": "Mailbox"},
                          "path": {"points": [{"x": 0.5, "y": 0.5, "z": 94.9228058}], "total_yards": 26.6}}, {},
        position_encoding="environment_q20", outbound_only=True,
        station_start="auction_house_route_start", advisory_inspection=True,
    )
    monkeypatch.setattr(route_continuation.bridge, "validate_collision_roundtrip_proof_manifest", lambda *_: binding)
    monkeypatch.setattr(route_continuation, "detour_path", lambda *_args: {
        "path": [[-8830.973, 94.88626, -670.0], [-8830.0, 94.9228058, -670.0]],
    })
    monkeypatch.setattr(route_continuation, "verify_prepared_tile", lambda *_args: [
        "pose_seeded", "connected_inspection", "route_planned",
    ])

    def stub_leg(output, _manifest, _indoor, _detour, source, target, _label):
        leg_file = output / f"{source}-to-{target}-plan.json"
        leg_file.write_text("{}")
        return leg_file

    monkeypatch.setattr(route_continuation, "build_leg", stub_leg)
    monkeypatch.setattr(route_continuation.go_station, "station_distance", lambda *_: 0.0)

    maximum = route_continuation.go_station.Q20_MAXIMUM
    curb_stop = route_continuation.go_station.StationPose(
        1453, 0, False, round(0.5 * maximum), round((0.5 + 0.973 / 60.0) * maximum),
    )
    prepared = route_continuation.prepare(
        trace, plan, proof, tmp_path / "short-continuation", lambda: curb_stop, expected_destination="mailbox",
    )
    assert prepared["source"] == "mailbox_route_stop"
    assert prepared["destination"] == "mailbox"

    too_close_dir = tmp_path / "within-arrival"
    already_inside = route_continuation.go_station.StationPose(
        1453, 0, False, round(0.5 * maximum), round((0.5 + 0.5 / 60.0) * maximum),
    )
    with pytest.raises(ValueError, match="0.85-yard destination arrival circle"):
        route_continuation.build_current_leg(
            too_close_dir, binding, json.loads(proof.read_text()),
            json.loads(indoor.read_text()), already_inside, "mailbox_route_stop",
        )
    assert not too_close_dir.exists()


def test_cache_recovered_station_start_persists_reusable_auction_house_start(tmp_path, monkeypatch):
    real_root = route_continuation.go_station.ROOT
    real_proof_path = real_root / "data/station-routes/jaxon-20261207-v1/paths/auction_house-to-mailbox-proof.json"
    real_proof = json.loads(real_proof_path.read_text())
    real_out = json.loads((real_root / "data/station-routes/jaxon-20261207-v1/paths/auction_house-to-mailbox-plan.json").read_text())
    real_ret = json.loads((real_root / "data/station-routes/jaxon-20261207-v1/paths/mailbox-to-auction_house-plan.json").read_text())

    shifted_x = real_out["path"]["points"][0]["x"] - 3.0 / 1737.504
    shifted_y = real_out["path"]["points"][0]["y"]
    rec_dir = tmp_path / "recovered"
    rec_dir.mkdir()
    rec_out = json.loads(json.dumps(real_out))
    rec_out["path"]["points"][0]["x"] = shifted_x
    rec_out["path"]["points"][0]["y"] = shifted_y
    rec_ret = json.loads(json.dumps(real_ret))
    rec_ret["path"]["points"][-1]["x"] = shifted_x
    rec_ret["path"]["points"][-1]["y"] = shifted_y
    rec_ret["destination"] = {"input": "Verified route stop", "id": "auction_house_route_start", "aliases_matched": []}

    plan_path = rec_dir / "auction_house_route_start-to-mailbox-plan.json"
    ret_path = rec_dir / "mailbox-to-auction_house_route_start-plan.json"
    proof_path = rec_dir / "auction_house_route_start-to-mailbox-proof.json"
    plan_path.write_text(json.dumps(rec_out))
    ret_path.write_text(json.dumps(rec_ret))
    from hashlib import sha256
    proof_path.write_text(json.dumps({
        **real_proof,
        "plan_sha256": sha256(plan_path.read_bytes()).hexdigest(),
        "return_plan": str(ret_path),
        "return_plan_sha256": sha256(ret_path.read_bytes()).hexdigest(),
        "station_start": {"id": "auction_house_route_start", "environment": "indoors", "join_radius_yards": 1.25},
    }))

    arrival_starts = tmp_path / "data/station-routes/arrival-starts"
    cached = route_continuation.cache_recovered_station_start(
        {"plan": str(plan_path), "proof": str(proof_path), "source": "auction_house_route_start", "destination": "mailbox"},
        source="auction_house", destination="mailbox", cache_root=arrival_starts,
    )
    assert cached is not None and cached.is_file()
    leg = route_continuation.go_station.verified_leg(cached, "auction_house", "mailbox")
    assert leg.binding.station_start == "auction_house"
    pose = route_continuation.go_station.StationPose(
        1453, 0, True,
        round(shifted_x * route_continuation.go_station.Q20_MAXIMUM),
        round(shifted_y * route_continuation.go_station.Q20_MAXIMUM),
    )
    distance = route_continuation.go_station.station_distance(pose, leg)
    assert distance is not None and distance < 0.01

    default_leg = route_continuation.go_station.verified_leg(
        real_root / "data/station-routes/catalog.json", "auction_house", "mailbox",
    )
    monkeypatch.setattr(route_continuation.go_station, "observe_station_pose", lambda *_: pose)
    matched = route_continuation.go_station.matching_leg(
        default_leg, [cached], real_root / "native/vox_locomotion/.build/debug/wowquant-locomotion",
        "auction_house", "mailbox",
    )
    assert matched.catalog == cached

    # CLI main(--start-refusal) persists without --replay-telemetry, skips on replay.
    trace = tmp_path / "trace.jsonl"
    trace.write_text("{}\n")
    cache_calls = []
    monkeypatch.setattr(route_continuation, "prepare_start", lambda *_a, **_kw: {
        "plan": str(plan_path), "proof": str(proof_path), "catalog": str(rec_dir / "catalog.json"),
        "source": "auction_house_route_start", "destination": "mailbox",
    })
    monkeypatch.setattr(route_continuation, "cache_recovered_station_start", lambda p, **kw: cache_calls.append((p, kw)))
    monkeypatch.setattr(route_continuation.go_station, "select_locomotion_bin", lambda *_: real_root / "unused")
    monkeypatch.setattr(route_continuation.go_station, "observe_station_pose", lambda *_: pose)
    monkeypatch.setattr(route_continuation.go_station, "stationary_pose", lambda *_: pose)
    route_continuation.main(["--prior-trace", str(trace), "--output-dir", str(tmp_path / "out1"), "--start-refusal"])
    assert len(cache_calls) == 1 and cache_calls[0][1] == {"source": "auction_house", "destination": "mailbox"}
    replay = tmp_path / "replay.jsonl"
    replay.write_text("{}\n")
    route_continuation.main([
        "--prior-trace", str(trace), "--output-dir", str(tmp_path / "out2"),
        "--start-refusal", "--replay-telemetry", str(replay),
    ])
    assert len(cache_calls) == 1


def test_start_refusal_from_mailbox_strips_canonical_mailbox_flags_and_persists_landing_recovery(tmp_path):
    real_root = route_continuation.go_station.ROOT
    release_dir = real_root / "data/locomotion-releases/station-doorway-reach-capture-recovery-20261207-v1"
    plan = release_dir / "mailbox-to-auction_house-plan.json"
    proof = release_dir / "mailbox-to-auction_house-proof.json"
    binding = route_continuation.bridge.validate_collision_roundtrip_proof_manifest(proof, plan)

    pose = route_continuation.go_station.StationPose(1453, 0, False, 647304, 740465)
    events = [
        {
            "event": "station_route_started",
            "from": "mailbox",
            "to": "auction_house",
            "started_at_epoch_ms": 1_796_659_000_000,
        },
        {
            "event": "station_route_error",
            "from": "mailbox",
            "to": "auction_house",
            "reason_code": "station_start_outside_cache",
            "actuation_started": False,
            "finished_at_epoch_ms": 1_796_659_000_100,
            "plan": str(plan),
            "proof": str(proof),
            "plan_sha256": binding.plan_sha256,
            "pose": vars(pose),
        },
    ]

    prepared = route_continuation.prepare_start_events(
        events, tmp_path / "recovery", lambda: pose, expected_destination="auction_house",
    )
    assert prepared["source"] == "mailbox_route_start"
    assert prepared["destination"] == "auction_house"
    assert prepared["start_q20"] == [647304, 740465]

    recovered_proof = json.loads((tmp_path / "recovery/mailbox_route_start-to-auction_house-proof.json").read_text())
    assert recovered_proof["station_start"]["id"] == "mailbox_route_start"
    assert "mailbox_alternate_terminal_q20" not in recovered_proof
    assert "mailbox_landing_recovery" not in recovered_proof
    assert "mailbox_signed_floor_rejoin" not in recovered_proof
    assert "replan_via_index" not in recovered_proof
    assert "auction_departure_stair_coast" not in recovered_proof
    assert recovered_proof["station_grounded_coast"] is True
    assert recovered_proof["unserved_renewal_recovery"] is True

    arrival_starts = tmp_path / "data/station-routes/arrival-starts"
    cached = route_continuation.cache_recovered_station_start(
        prepared, source="mailbox", destination="auction_house", cache_root=arrival_starts,
    )
    assert cached is not None and cached.is_file()
    cached_leg = route_continuation.go_station.verified_leg(cached, "mailbox", "auction_house")
    cached_proof = json.loads(cached_leg.proof.read_text())
    assert cached_proof["station_start"]["id"] == "mailbox"
    assert cached_proof["mailbox_landing_recovery"] is True
    assert cached_proof["mailbox_signed_floor_rejoin"] is True
    assert cached_proof["mailbox_alternate_terminal_q20"] == [640662, 739048]
    distance = route_continuation.go_station.station_distance(pose, cached_leg)
    assert distance is not None and distance < 0.01


def test_continuation_supports_thurman_mullby_no_locally_connected_forward_direction(tmp_path, monkeypatch):
    trace = tmp_path / "thurman-no-local-forward.jsonl"
    plan = tmp_path / "thurman_mullby-to-mailbox-plan.json"
    proof = tmp_path / "thurman_mullby-to-mailbox-proof.json"
    indoor = tmp_path / "indoor.json"
    plan.write_text("{}")
    indoor.write_text(json.dumps({"anchor": {"uiMapID": 1453, "physicalMapID": 0}}))
    proof.write_text(json.dumps({
        "prepared_trajectory_tile": {},
        "indoor_proof": str(indoor),
        "grounded_coast": True,
    }))
    trace.write_text("\n".join(map(json.dumps, [
        {"event": "station_route_started", "from": "thurman_mullby", "to": "mailbox",
         "started_at_epoch_ms": 1796680379999},
        {"event": "bridge_event",
         "payload": {"event": "collision_roundtrip_replan", "pose_token": 539, "remaining_yards": 52.09467115972823}},
        {"event": "bridge_event",
         "payload": {"error": "Collision roundtrip: no locally connected forward direction", "event": "error"}},
        {"event": "collision_roundtrip_shutdown_finished", "actuator_release_method": "terminal_receipt"},
        {"event": "qwen_ghost_supervisor_error",
         "error": "Collision roundtrip: no locally connected forward direction"},
        {"event": "collision_roundtrip_attempt_finished", "outcome": "failed",
         "finished_at_epoch_ms": 1796680403768, "plan": str(plan),
         "collision_roundtrip_proof": str(proof)},
    ])))
    binding = route_continuation.bridge.CollisionRoundtripBinding(
        "out", "return", {"destination": {"id": "mailbox"}}, {},
        position_encoding="environment_q20", outbound_only=True,
        station_start="thurman_mullby", advisory_inspection=True,
    )
    monkeypatch.setattr(route_continuation.bridge, "validate_collision_roundtrip_proof_manifest", lambda *_: binding)
    pose = route_continuation.go_station.StationPose(1453, 0, True, 643487, 719559)
    captured = {}

    def fake_build_leg(output, leg_binding, manifest, leg_indoor, leg_pose, origin):
        captured["origin"] = origin
        captured["indoors"] = leg_pose.indoors
        return {"source": origin, "destination": "mailbox"}

    monkeypatch.setattr(route_continuation, "build_current_leg", fake_build_leg)
    result = route_continuation.prepare(
        trace, plan, proof, tmp_path / "continuation", lambda: pose, expected_destination="mailbox",
    )
    assert result["source"] == "mailbox_route_stop"
    assert result["prior_finished_at_ms"] == 1796680403768
    assert captured == {"origin": "mailbox_route_stop", "indoors": True}


@pytest.mark.parametrize("station_start,destination,expected_origin,indoors", [
    ("mailbox", "auction_house", "mailbox_route_start", False),
    ("mailbox_route_start", "auction_house", "mailbox_route_start", True),
    ("auction_house", "mailbox", "mailbox_route_stop", False),
    ("thurman_mullby", "mailbox", "mailbox_route_stop", True),
    ("mailbox", "thurman_mullby", "merchant_route_stop", False),
])
@pytest.mark.parametrize("error_text", [
    "Collision roundtrip: no fresh authenticated capture",
    "Collision roundtrip: no fresh authenticated stationary capture",
])
def test_continuation_handles_no_fresh_authenticated_capture_with_zero_frames(
    tmp_path, monkeypatch, station_start, destination, expected_origin, indoors, error_text,
):
    trace = tmp_path / f"{station_start}-to-{destination}-capture-timeout.jsonl"
    plan = tmp_path / f"{station_start}-to-{destination}-plan.json"
    proof = tmp_path / f"{station_start}-to-{destination}-proof.json"
    indoor = tmp_path / "indoor.json"
    plan.write_text("{}")
    indoor.write_text(json.dumps({"anchor": {"uiMapID": 1453, "physicalMapID": 0}}))
    proof.write_text(json.dumps({
        "prepared_trajectory_tile": {},
        "indoor_proof": str(indoor),
        "grounded_coast": True,
    }))
    trace.write_text("\n".join(map(json.dumps, [
        {"event": "station_route_started", "from": station_start, "to": destination,
         "started_at_epoch_ms": 1796682698365},
        {"event": "trusted_actuator_started", "status": {"held_mask": 0}},
        {"event": "bridge_event", "payload": {
            "event": "collision_roundtrip_capture_timeout",
            "frames_after_receipt": 0,
            "fresh_moving_frames": 0,
            "has_forward_proof": False,
            "latest_age_ms": 0,
            "latest_sequence": 0,
            "stale_frames_after_receipt": 0,
            "wait_budget_ms": 1000,
        }},
        {"event": "bridge_event", "payload": {"event": "error", "error": error_text}},
        {"event": "collision_roundtrip_shutdown_finished", "actuator_release_method": "terminal_receipt"},
        {"event": "qwen_ghost_supervisor_error", "error": error_text},
        {"event": "collision_roundtrip_attempt_finished", "outcome": "failed",
         "finished_at_epoch_ms": 1796682717225, "plan": str(plan),
         "collision_roundtrip_proof": str(proof)},
    ])))
    binding = route_continuation.bridge.CollisionRoundtripBinding(
        "out", "return", {"destination": {"id": destination}}, {},
        position_encoding="environment_q20", outbound_only=True,
        station_start=station_start, advisory_inspection=True,
    )
    monkeypatch.setattr(route_continuation.bridge, "validate_collision_roundtrip_proof_manifest", lambda *_: binding)
    pose = route_continuation.go_station.StationPose(1453, 0, indoors, 643487, 719559)
    captured = {}

    def fake_build_leg(output, leg_binding, manifest, leg_indoor, leg_pose, origin):
        captured["origin"] = origin
        captured["indoors"] = leg_pose.indoors
        return {"source": origin, "destination": destination}

    monkeypatch.setattr(route_continuation, "build_current_leg", fake_build_leg)
    result = route_continuation.prepare(
        trace, plan, proof, tmp_path / "continuation", lambda: pose, expected_destination=destination,
    )
    assert result["source"] == expected_origin
    assert result["destination"] == destination
    assert result["prior_finished_at_ms"] == 1796682717225
    assert captured == {"origin": expected_origin, "indoors": indoors}


def test_continuation_refuses_non_capture_timeout_stale_telemetry(tmp_path, monkeypatch):
    trace = tmp_path / "stale-health.jsonl"
    plan = tmp_path / "plan.json"
    proof = tmp_path / "proof.json"
    plan.write_text("{}")
    proof.write_text("{}")
    trace.write_text("\n".join(map(json.dumps, [
        {"event": "station_route_started", "from": "mailbox", "to": "auction_house",
         "started_at_epoch_ms": 1796682698365},
        {"event": "collision_roundtrip_shutdown_finished", "actuator_release_method": "terminal_receipt"},
        {"event": "qwen_ghost_supervisor_error", "error": "shared capture health file is stale (5.2s > 2s)"},
        {"event": "collision_roundtrip_attempt_finished", "outcome": "failed",
         "finished_at_epoch_ms": 1796682717225, "plan": str(plan),
         "collision_roundtrip_proof": str(proof)},
    ])))
    with pytest.raises(ValueError, match="signed continuity stop"):
        route_continuation.prepare(
            trace, plan, proof, tmp_path / "continuation", lambda: None, expected_destination="auction_house",
        )


def test_continuation_handles_turn_stationary_timeout_and_uses_logged_recovery_proof(tmp_path, monkeypatch):
    trace = tmp_path / "mailbox-turn-stationary-timeout.jsonl"
    plan = tmp_path / "mailbox-to-auction_house-plan.json"
    recovery_dir = tmp_path / "mailbox-recovery-proofs"
    recovery_dir.mkdir()
    recovery_proof = recovery_dir / "recovery-proof.json"
    indoor = tmp_path / "indoor.json"
    plan.write_text("{}")
    indoor.write_text(json.dumps({"anchor": {"uiMapID": 1453, "physicalMapID": 0}}))
    recovery_proof.write_text(json.dumps({
        "prepared_trajectory_tile": {},
        "indoor_proof": str(indoor),
        "grounded_coast": True,
    }))
    trace.write_text("\n".join(map(json.dumps, [
        {"event": "station_route_started", "from": "mailbox", "to": "auction_house",
         "started_at_epoch_ms": 1796687078184},
        {"event": "trusted_actuator_started", "status": {"held_mask": 0}},
        {"event": "bridge_event", "payload": {
            "context": "turn",
            "event": "collision_roundtrip_stationary_timeout",
            "frames_after_receipt": 1,
            "fresh_moving_frames": 0,
            "latest_age_ms": 46.463584,
            "latest_sequence": 124,
            "stale_frames_after_receipt": 0,
            "stationary_position_changes": 0,
            "used_settling_grace": False,
        }},
        {"event": "bridge_event", "payload": {
            "event": "error",
            "error": "Collision roundtrip: no fresh authenticated stationary capture",
        }},
        {"event": "collision_roundtrip_shutdown_finished", "actuator_release_method": "terminal_receipt"},
        {"event": "qwen_ghost_supervisor_error",
         "error": "Collision roundtrip: no fresh authenticated stationary capture"},
        {"event": "collision_roundtrip_attempt_finished", "outcome": "failed",
         "finished_at_epoch_ms": 1796687092080, "plan": str(plan),
         "collision_roundtrip_proof": str(recovery_proof)},
    ])))
    binding = route_continuation.bridge.CollisionRoundtripBinding(
        "out", "return", {"destination": {"id": "auction_house"}}, {},
        position_encoding="environment_q20", outbound_only=True,
        station_start="mailbox", advisory_inspection=True,
    )
    monkeypatch.setattr(route_continuation.bridge, "validate_collision_roundtrip_proof_manifest", lambda *_: binding)
    pose = route_continuation.go_station.StationPose(1453, 0, False, 646600, 740915)
    captured = {}

    def fake_build_leg(output, leg_binding, manifest, leg_indoor, leg_pose, origin):
        captured["origin"] = origin
        captured["indoors"] = leg_pose.indoors
        return {"source": origin, "destination": "auction_house"}

    monkeypatch.setattr(route_continuation, "build_current_leg", fake_build_leg)
    result = route_continuation.prepare(
        trace, None, None, tmp_path / "continuation", lambda: pose, expected_destination="auction_house",
    )
    assert result["source"] == "mailbox_route_start"
    assert result["destination"] == "auction_house"
    assert result["prior_finished_at_ms"] == 1796687092080
    assert captured == {"origin": "mailbox_route_start", "indoors": False}
