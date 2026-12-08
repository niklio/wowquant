from datetime import UTC, datetime
import json
import sqlite3

import pytest

from wowquant.owner_intent import control_intent, owner_authority


@pytest.mark.parametrize("message,intent", [
    ("okay i'll take over for a while", "take"),
    ("I’m taking over to play", "take"),
    ("I’m giving back control", "give"),
    ("okay, im done playint. Run strategy for next 48h", "give"),
    ("why is it reconciling when I haven't played?", None),
    ("When I say \"I’m giving back control\", do the checks", None),
    ("I'm taking over to play later", None),
    ("I'm taking over to play. I'm giving back control.", None),
])
def test_only_unambiguous_human_control_phrases(message, intent):
    assert control_intent(message) == intent


def test_only_latest_direct_input_in_the_bound_chat_authorizes(tmp_path):
    codex = tmp_path / "codex"
    sessions = codex / "sessions"
    sessions.mkdir(parents=True)
    log = sessions / "bound.jsonl"
    thread = "01a222b7-0e83-7b33-9483-1b9132bddb6f"
    session = tmp_path / "execution"
    session.mkdir()
    (session / "owner-message-source.json").write_text(json.dumps({"executor_thread_id": thread}))
    with sqlite3.connect(codex / "state_5.sqlite") as db:
        db.execute("CREATE TABLE threads (id TEXT PRIMARY KEY, rollout_path TEXT)")
        db.execute("INSERT INTO threads VALUES (?, ?)", (thread, str(log)))

    def append(at, role, message):
        event = {"timestamp": datetime.fromtimestamp(at, UTC).isoformat(), "type": "response_item", "payload": {
            "type": "message", "role": role, "content": [{"type": "input_text", "text": message}],
        }}
        with log.open("a") as stream:
            stream.write(json.dumps(event, separators=(",", ":")) + "\n")

    append(110, "user", "I'm taking over to play.")
    append(111, "assistant", "I'm giving back control.")
    append(112, "user", '<codex_internal_context source="user_goal">I am giving back control.</codex_internal_context>')
    with pytest.raises(ValueError, match="explicitly say to give"):
        owner_authority(session, "give", 100, 115, codex_root=codex)
    assert owner_authority(session, "take", 100, 115, codex_root=codex)["at_ms"] == 110000
    append(116, "user", "I'm giving back control.")
    accepted = owner_authority(session, "give", 110, 117, codex_root=codex)
    assert accepted["executor_thread_id"] == thread and accepted["at_ms"] == 116000
    with pytest.raises(ValueError, match="explicitly say to give"):
        owner_authority(session, "give", 116, 117, codex_root=codex)
    append(118, "user", "I haven't played.")
    with pytest.raises(ValueError, match="explicitly say to give"):
        owner_authority(session, "give", 110, 119, codex_root=codex)
