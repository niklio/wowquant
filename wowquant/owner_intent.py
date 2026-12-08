"""Read explicit control-change instructions from the bound Codex executor chat."""

from contextlib import closing
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
import unicodedata
from uuid import UUID


TRANSCRIPT_TAIL_BYTES = 64 * 1024 * 1024
TAKE = re.compile(
    r"(?:(?:i(?:'m|m| am)|i(?:'ll| will)) (?:taking|take) over"
    r"(?: to play| for a while| for a bit| now)?|let me take over(?: to play)?|pause (?:the )?strategy so i can play)"
)
GIVE = re.compile(
    r"(?:(?:i(?:'m|m| am) )?(?:giving|handing) (?:back control|control back)(?: to (?:you|the executor))?"
    r"|(?:i(?:'m|m| am) )?done play(?:ing|int|in)|(?:you can |executor[, ]+)?take back over(?: now)?"
    r"|resume (?:the )?strategy(?: now)?)"
)


def control_intent(text):
    normalized = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    # Phrases quoted for discussion do not change control.
    if any(marker in normalized for marker in ('"', '“', '”', '`')):
        return None
    found = set()
    for sentence in re.split(r"[.!?\n]+", normalized):
        sentence = " ".join(sentence.strip().split())
        sentence = re.sub(r"^(?:ok(?:ay)?|alright|hey)[\s,]+", "", sentence)
        if TAKE.fullmatch(sentence):
            found.add("take")
        if GIVE.fullmatch(sentence):
            found.add("give")
    return found.pop() if len(found) == 1 else None


def latest_owner_message(log, *, now):
    """Read human-authored inputs only, ignoring goal and environment context."""
    last = None
    with log.open("rb") as stream:
        end = stream.seek(0, 2)
        offset = max(0, end - TRANSCRIPT_TAIL_BYTES)
        stream.seek(offset)
        if offset:
            stream.readline()
        while stream.tell() < end and (line := stream.readline()):
            if b'"response_item"' not in line[:300] or b'"role":"user"' not in line[:600]:
                continue
            try:
                event = json.loads(line)
                payload = event["payload"]
                if event["type"] != "response_item" or payload.get("type") != "message" or payload.get("role") != "user":
                    continue
                chunks = [entry["text"] for entry in payload["content"] if entry.get("type") == "input_text"]
                text = "\n".join(chunks).strip()
                if not text or text.startswith(("<codex_internal_context", "<environment_context")):
                    continue
                stamp = datetime.fromisoformat(event["timestamp"])
                if stamp.tzinfo is None:
                    continue
                at_ms = int(stamp.timestamp() * 1000)
                if not 0 < at_ms <= (now + 1) * 1000:
                    continue
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
            last = {"action": control_intent(text), "at_ms": at_ms, "message_sha256": sha256(line).hexdigest()}
    return last


def owner_authority(session, action, after, now, *, codex_root=None):
    path = session / "owner-message-source.json"
    try:
        binding = json.loads(path.read_text())
        thread_id = str(UUID(binding["executor_thread_id"]))
        codex = (codex_root or Path.home() / ".codex").resolve()
        with closing(sqlite3.connect((codex / "state_5.sqlite").as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute("SELECT rollout_path FROM threads WHERE id=?", (thread_id,)).fetchone()
        log = Path(row[0]).resolve() if row else None
        if log is None or log.suffix != ".jsonl" or not log.is_relative_to(codex / "sessions"):
            raise ValueError("No live transcript is bound to this execution session")
        latest = latest_owner_message(log, now=now)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error) as exc:
        raise ValueError("Could not verify the owner request in the bound executor chat") from exc
    if not latest or latest["action"] != action or latest["at_ms"] <= after * 1000:
        raise ValueError(f"The owner must explicitly say to {action} control in the executor chat")
    return {**latest, "executor_thread_id": thread_id}
