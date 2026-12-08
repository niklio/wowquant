"""Canonical model-facing action vocabulary for visual locomotion."""

from __future__ import annotations


# Keep this tuple small and stable: it is shared by the 10 Hz shadow loop,
# decision service, and provider adapters.  Terminal/failed states are local
# controller outcomes, not choices offered to the model.
LOCOMOTION_ACTIONS = (
    "forward",
    "jump_forward",
    "turn_left",
    "turn_right",
    "strafe_left",
    "strafe_right",
)

FAIL_CLOSED_ACTION = "stop"

DISCRETE_CONTROL_MODE = "discrete_10hz"
COMPATIBLE_CONTROL_MODES = frozenset({
    DISCRETE_CONTROL_MODE,
    "continuous_2hz",
})
