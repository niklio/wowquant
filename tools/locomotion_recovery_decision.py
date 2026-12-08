#!/usr/bin/env python3
"""Choose one VoxAzeroth-compatible recovery tool with OpenAI Decisions.

This helper is intentionally a sparse boundary: the 20 Hz Swift servo owns
ordinary locomotion, and this process is invoked only after measured movement
falls below VoxAzeroth's obstruction threshold.  It reads one JSON request on
stdin and emits one bounded action; it never sends game input.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from wowquant.navigation import OpenAIDecisionModel  # noqa: E402
from wowquant.openai_decisions import (  # noqa: E402
    DecisionSpendGuard,
    OpenAIDecisionsTransport,
)


MODEL_ACTIONS = frozenset({
    "forward", "jump_forward", "turn_left", "turn_right",
    "strafe_left", "strafe_right",
})
INTERNAL_ESCALATION_TOKEN = "ESCALATE"
MINIMUM_MODEL_CONFIDENCE = 0.35

TOKEN_ACTIONS = {
    "ADVANCE_SHORT": "forward",
    "ADVANCE_LONG": "forward",
    "ROTATE_LEFT_SHORT": "turn_left",
    "ROTATE_LEFT_LONG": "turn_left",
    "ROTATE_RIGHT_SHORT": "turn_right",
    "ROTATE_RIGHT_LONG": "turn_right",
    "STEP_LEFT": "strafe_left",
    "STEP_RIGHT": "strafe_right",
    "JUMP": "jump_forward",
}
TOKENS = frozenset((*TOKEN_ACTIONS, INTERNAL_ESCALATION_TOKEN))

if not set(TOKEN_ACTIONS.values()) <= MODEL_ACTIONS:
    raise RuntimeError("recovery token mapping escaped the locomotion action space")


def _choose_token(action: str, allowed: list[str], request: Mapping[str, Any]) -> str:
    candidates = [
        token for token in allowed
        if token in TOKEN_ACTIONS and TOKEN_ACTIONS[token] == action
    ]
    if not candidates:
        return INTERNAL_ESCALATION_TOKEN
    if len(candidates) == 1:
        return candidates[0]
    bearing = request.get("goal_bearing_radians")
    magnitude = abs(float(bearing)) if isinstance(bearing, (int, float)) else 0.0
    distance = float(request.get("distance_to_goal_yards", 0.0))
    if action == "forward":
        preferred = "ADVANCE_LONG" if distance > 8 else "ADVANCE_SHORT"
    elif action == "turn_left":
        preferred = "ROTATE_LEFT_LONG" if magnitude >= 0.6 else "ROTATE_LEFT_SHORT"
    elif action == "turn_right":
        preferred = "ROTATE_RIGHT_LONG" if magnitude >= 0.6 else "ROTATE_RIGHT_SHORT"
    else:
        preferred = candidates[0]
    return preferred if preferred in candidates else candidates[0]


def decide(
    request: Mapping[str, Any],
    model: OpenAIDecisionModel,
) -> dict[str, Any]:
    raw_allowed = request.get("allowed_actions")
    if not isinstance(raw_allowed, list) or not raw_allowed:
        raise ValueError("allowed_actions must be a nonempty list")
    allowed = [str(value) for value in raw_allowed]
    if len(set(allowed)) != len(allowed) or any(value not in TOKENS for value in allowed):
        raise ValueError("allowed_actions contains an unknown or duplicate action")
    frame = request.get("frame_ref")
    if not isinstance(frame, str) or not frame.startswith((
        "data:image/jpeg;base64,", "data:image/png;base64,"
    )):
        raise ValueError("frame_ref must be an inline JPEG or PNG")

    model_actions = list(dict.fromkeys(
        TOKEN_ACTIONS[token] for token in allowed if token in TOKEN_ACTIONS
    ))
    if not model_actions:
        return {
            "action": INTERNAL_ESCALATION_TOKEN,
            "model_action": None,
            "confidence": 1.0,
            "rationale": "no model-facing recovery action remained",
            "assessment": {
                "water_hazard_probability": 0.0,
                "progress_probability": 0.0,
                "action_probability": 1.0,
            },
        }
    history = request.get("recent_outcomes", [])
    context = {
        "goal": str(request.get("goal", "resume calibrated route"))[:120],
        "allowed_actions": model_actions,
        "frame_ref": frame,
        "phase": "navigate",
        "scan_budget_remaining": 0,
        "recovery_from_water": False,
        "goal_bearing_radians": request.get("goal_bearing_radians"),
        "distance_to_goal_yards": request.get("distance_to_goal_yards"),
        "attempt": request.get("attempt", 0),
        "recent_outcomes": history[-4:] if isinstance(history, list) else [],
        "visual_summary": (
            "Measured forward motion was blocked or substantially slowed. "
            "Choose one short detour or clearance probe. Do not teleport, hearth, "
            "enter visible water, or repeat the failed translation."
        ),
        "hard_rules": [
            "never teleport or hearth",
            "do not enter water",
            "one bounded recovery action only",
            "prefer lateral clearance or a turn toward visible open ground after a collision",
        ],
    }
    choice = model.choose(context)
    token = (
        INTERNAL_ESCALATION_TOKEN
        if choice.confidence < MINIMUM_MODEL_CONFIDENCE
        else _choose_token(choice.action, allowed, request)
    )
    if token == INTERNAL_ESCALATION_TOKEN and token not in allowed:
        raise ValueError("model decision requires unavailable local escalation")
    return {
        "action": token,
        "model_action": choice.action,
        "confidence": choice.confidence,
        "rationale": choice.rationale,
        "assessment": {
            "water_hazard_probability": model.last_assessment.water_hazard_probability,
            "progress_probability": model.last_assessment.progress_probability,
            "action_probability": model.last_assessment.action_probability,
        },
    }


def main() -> None:
    request = json.load(sys.stdin)
    if not isinstance(request, Mapping):
        raise ValueError("request must be an object")
    guard = DecisionSpendGuard()
    model = OpenAIDecisionModel(OpenAIDecisionsTransport(spend_guard=guard))
    result = decide(request, model)
    result["budget"] = guard.status()
    print(json.dumps(result, separators=(",", ":"), sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(json.dumps({"error": type(exc).__name__}, separators=(",", ":")), flush=True)
        raise SystemExit(2)
