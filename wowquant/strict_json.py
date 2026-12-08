"""Closed JSON decoding helpers used at security-sensitive boundaries."""

from __future__ import annotations

import json
from typing import Any


class DuplicateJSONKeyError(ValueError):
    """Raised when one decoded JSON object contains the same key twice."""


def _closed_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise DuplicateJSONKeyError(f"duplicate JSON object key: {key!r}")
        result[key] = value
    return result


def strict_json_loads(value: str | bytes | bytearray) -> Any:
    """Decode JSON while rejecting duplicate object keys at every depth."""

    return json.loads(value, object_pairs_hook=_closed_object_pairs)
