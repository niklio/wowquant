"""Stream-only audit extraction of non-deployable Codex locomotion receipts.

No screenshot bytes are written.  The output is deliberately a *candidate* schema,
not the synchronized/lossless training manifest accepted by local_policy_training.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import re
from typing import Mapping


KEY_ACTIONS = {
    "w": "forward", "up": "forward", "a": "turn_left", "left": "turn_left",
    "d": "turn_right", "right": "turn_right", "q": "strafe_left",
    "e": "strafe_right",
}
RECOVERY_TERMS = (
    "recover", "unstuck", "stuck", "corpse", "ghost", "death", "dead",
    "water", "canal", "dock", "ramp", "wall", "ledge", "lip", "escape",
    "clearing",
)
PRESS = re.compile(
    r"(?P<receiver>[A-Za-z_$][\w$]*)\.pressKey\(\s*['\"](?P<key>[^'\"]+)['\"]"
    r"\s*,\s*\{(?P<options>[^}]*)\}\s*\)"
)
DURATION = re.compile(r"durationMs\s*:\s*(\d+(?:\.\d+)?)")
SCREEN = re.compile(r"(?P<receiver>[A-Za-z_$][\w$]*)\.(?:getAXStateAndScreenshot|getScreenshot|screenshot)\s*\(")
CONTROL = re.compile(r"\.(?:pressKey|keyDown|keyUp|click|type|scroll|drag)\s*\(")


@dataclass(frozen=True)
class FrameRef:
    receiver: str
    line: int
    output: int
    timestamp_ns: int
    mime: str
    generation: int


@dataclass
class Call:
    receiver: str | None
    timestamp_ns: int
    title: str
    control: bool
    action: str | None
    duration_ms: float | None
    rejection: str | None
    frame: FrameRef | None = None


def _ns(value: object) -> int:
    if not isinstance(value, str):
        return 0
    try:
        return int(datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp() * 1e9)
    except ValueError:
        return 0


def _arguments(payload: Mapping[str, object]) -> tuple[str, str]:
    value = payload.get("arguments")
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return "", ""
    if not isinstance(value, dict):
        return "", ""
    code, title = value.get("code"), value.get("title")
    return (code if isinstance(code, str) else "", title if isinstance(title, str) else "")


def _parse_action(
    code: str, title: str, maximum_duration_ms: float, include_recovery: bool
) -> tuple[str | None, float | None, str | None, str | None]:
    matches = list(PRESS.finditer(code))
    receivers = {match.group("receiver") for match in matches}
    screen = SCREEN.search(code)
    receiver = next(iter(receivers)) if len(receivers) == 1 else (
        screen.group("receiver") if screen else None
    )
    if not matches:
        return None, None, receiver, "not_movement"
    if not include_recovery and any(term in title.lower() for term in RECOVERY_TERMS):
        return None, None, receiver, "recovery_title"
    if len(receivers) != 1:
        return None, None, receiver, "multiple_receivers"
    if re.search(r"\b(?:for|while)\s*\(", code):
        return None, None, receiver, "loop_or_repetition"
    values: list[tuple[str, float]] = []
    for match in matches:
        duration = DURATION.search(match.group("options"))
        if not duration:
            return None, None, receiver, "missing_duration"
        values.append((match.group("key").lower(), float(duration.group(1))))
    if len(values) == 1 and values[0][0] in KEY_ACTIONS:
        action, duration = KEY_ACTIONS[values[0][0]], values[0][1]
    elif (
        len(values) == 2 and "Promise.all" in code
        and {key for key, _ in values} in ({"w", "space"}, {"up", "space"})
    ):
        space_duration = next(duration for key, duration in values if key == "space")
        if space_duration > 250:
            return None, None, receiver, "long_jump_press"
        action = "jump_forward"
        duration = next(duration for key, duration in values if key != "space")
    elif any(key in KEY_ACTIONS for key, _ in values):
        return None, None, receiver, "compound_or_unknown_key"
    else:
        return None, None, receiver, "not_movement"
    if not 0 < duration <= maximum_duration_ms:
        return None, None, receiver, "duration_out_of_range"
    return action, duration, receiver, None


def extract_codex_candidates(
    session_path: str | Path,
    *,
    maximum_duration_ms: float = 1_000,
    maximum_frame_age_seconds: float = 120,
    episode_gap_seconds: float = 180,
    include_recovery: bool = False,
) -> tuple[list[Mapping[str, object]], Mapping[str, object]]:
    source = Path(session_path).resolve()
    calls: dict[str, Call] = {}
    frames: dict[str, FrameRef] = {}
    generations: Counter[str] = Counter()
    accepted: list[tuple[str, Call]] = []
    counts: Counter[str] = Counter()
    maximum_age_ns = int(maximum_frame_age_seconds * 1e9)

    with source.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                envelope = json.loads(line)
            except json.JSONDecodeError:
                counts["invalid_json_lines"] += 1
                continue
            payload = envelope.get("payload") if isinstance(envelope, dict) else None
            if not isinstance(payload, dict):
                continue
            timestamp = _ns(envelope.get("timestamp"))
            if (
                envelope.get("type") == "response_item"
                and payload.get("type") == "function_call"
                and payload.get("namespace") == "mcp__cua_repl"
                and payload.get("name") == "js"
            ):
                call_id = payload.get("call_id")
                if not isinstance(call_id, str):
                    continue
                code, title = _arguments(payload)
                action, duration, receiver, rejection = _parse_action(
                    code, title, maximum_duration_ms, include_recovery
                )
                call = Call(
                    receiver, timestamp, title, bool(CONTROL.search(code)), action,
                    duration, rejection,
                )
                if action and receiver:
                    counts["atomic_action_requests"] += 1
                    frame = frames.get(receiver)
                    if frame is None:
                        call.rejection = "no_prior_frame"
                    elif frame.generation != generations[receiver]:
                        call.rejection = "intervening_control"
                    elif not 0 <= timestamp - frame.timestamp_ns <= maximum_age_ns:
                        call.rejection = "frame_too_old_or_future"
                    else:
                        call.frame = frame
                elif rejection != "not_movement":
                    counts[f"rejected.{rejection}"] += 1
                calls[call_id] = call
                if call.control and receiver:
                    generations[receiver] += 1
                continue

            if envelope.get("type") == "event_msg" and payload.get("type") == "item_completed":
                item = payload.get("item")
                if not isinstance(item, dict) or item.get("type") != "McpToolCall":
                    continue
                call_id = item.get("id")
                call = calls.get(call_id) if isinstance(call_id, str) else None
                if not call or not call.action:
                    continue
                if item.get("status") != "completed":
                    counts["rejected.failed_tool_call"] += 1
                elif not call.frame:
                    counts[f"rejected.{call.rejection or 'unjoined'}"] += 1
                else:
                    accepted.append((call_id, call))
                    counts[f"accepted.{call.action}"] += 1
                continue

            if envelope.get("type") == "response_item" and payload.get("type") == "function_call_output":
                call_id = payload.get("call_id")
                call = calls.get(call_id) if isinstance(call_id, str) else None
                output = payload.get("output")
                if not call or not call.receiver or not isinstance(output, list):
                    continue
                for index, item in enumerate(output):
                    url = item.get("image_url") if isinstance(item, dict) else None
                    if isinstance(url, str) and url.startswith("data:image/"):
                        mime = url[5 : url.find(";")]
                        frames[call.receiver] = FrameRef(
                            call.receiver, line_number, index, timestamp, mime,
                            generations[call.receiver],
                        )
                        counts[f"screenshots.{mime}"] += 1

    accepted.sort(key=lambda pair: (pair[1].timestamp_ns, pair[0]))
    records: list[Mapping[str, object]] = []
    episode = 0
    previous: Call | None = None
    previous_action = None
    for call_id, call in accepted:
        assert call.frame and call.receiver and call.action and call.duration_ms is not None
        if (
            previous is None or previous.receiver != call.receiver
            or call.timestamp_ns - previous.timestamp_ns > int(episode_gap_seconds * 1e9)
        ):
            episode += 1
            previous_action = None
        frame = call.frame
        records.append({
            "candidate_schema_version": 1,
            "candidate_only": True,
            "sample_id": call_id,
            "episode_id": f"codex-{episode:04d}",
            "frame_sequence": None,
            "context_frame_sequence": None,
            "captured_at_ns": frame.timestamp_ns,
            "context_observed_at_ns": None,
            "teacher_decided_at_ns": call.timestamp_ns,
            "frame_path": f"codex-jsonl:{source}#line={frame.line}&output={frame.output}",
            "frame_encoding": frame.mime.removeprefix("image/"),
            "frame_content_sha256": None,
            "source_frame_ref": {
                "session_path": str(source), "line_number": frame.line,
                "output_index": frame.output, "mime_type": frame.mime,
            },
            "action": call.action,
            "teacher_action_duration_ms": call.duration_ms,
            "teacher_receipt_id": call_id,
            "label_quality": "open_loop_tool_action",
            "episode_outcome": "unknown",
            "context": {
                "relative_bearing_radians": None, "cross_track": None,
                "distance_to_waypoint": None, "progress_delta": None,
                "speed": None, "stuck_seconds": None,
                "previous_action": previous_action,
            },
            "audit_title": call.title,
        })
        previous, previous_action = call, call.action

    audit = {
        "candidate_schema_version": 1,
        "source": str(source),
        "records": len(records),
        "episodes_by_gap": episode,
        "counts": dict(sorted(counts.items())),
        "deployment_eligible": False,
        "ineligibility_reasons": [
            "lossy CUA JPEG rather than synchronized lossless capture",
            "missing same-frame route context and causal sequence identity",
            "open-loop executor receipt rather than 10 Hz teacher label",
            "unknown episode outcome",
            "no MobileCLIP embedding cache",
        ],
    }
    return records, audit


def write_extraction(
    records: list[Mapping[str, object]], audit: Mapping[str, object],
    candidate_path: str | Path, audit_path: str | Path,
) -> None:
    candidates = Path(candidate_path)
    candidates.parent.mkdir(parents=True, exist_ok=True)
    with candidates.open("w", encoding="utf-8") as stream:
        for record in records:
            json.dump(record, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
    report = Path(audit_path)
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("w", encoding="utf-8") as stream:
        json.dump(audit, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")

