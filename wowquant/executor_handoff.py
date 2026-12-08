"""Owner-controlled handoffs and a receipt-backed manual inventory queue."""

import argparse
import fcntl
import json
import os
import sqlite3
import stat
import tempfile
import time
from contextlib import closing
from datetime import datetime
from pathlib import Path
from urllib.request import Request, urlopen

from .handoff_inventory import inventory_baseline
from .ingredient_stock import verified_bag_stock
from .owner_intent import owner_authority
from .quest_items import protected_items
from .store import ROOT, config, craft_claim_ticket_keys, saved

SESSIONS = ROOT / "data/trading-sessions"
QUEUE_SCHEMA = "wowquant.manual_executor_queue.v1"
CLEANUP_STEPS = (
    ("bank_quest_items", "bank", "Bank quest items and items reserved by RestedXP."),
    ("vendor_junk", "merchant", "Vendor confirmed gray junk at its verified payout."),
    ("auction_crafting_materials", "auction_house", "List unreserved, tradable crafting materials."),
    ("resume_paused_execution", None, "Verify final inventory and receipts, then resume the paused run."),
)
PREFLIGHT_STEPS = (
    ("reconcile_inventory", None, "Capture one post-handoff inventory across bags, bank, My Auctions, and mail."),
    ("verify_inventory_dashboard", None, "Verify the dashboard has picked up all four observations."),
)
STEPS = PREFLIGHT_STEPS + CLEANUP_STEPS
DASHBOARD_URL = os.environ.get(
    "WOWQUANT_DASHBOARD_URL",
    "http://127.0.0.1:9087/api/portfolio?view=character",
)
HANDOFF_CAPTURE_STATIONS = {"bags": None, "bank": "bank", "mail": "mailbox", "merchant": "unknown",
                            "ah": "auction_house", "ah_neutral": "unknown", "quote": "auction_house", "account": None}
HANDOFF_CAPTURE_WINDOWS = {"bank": "Personal Bank", "mail": "Mailbox", "merchant": "Merchant",
                           "ah": "Auction House", "ah_neutral": "Blackwater Auction House", "quote": "Auction House"}
BASELINE_CAPTURE_PLACES = ("bags", "bank", "mail", "ah", "ah_neutral")
CLEANUP_CAPTURE_PLACES = {"bank_quest_items": "bank", "vendor_junk": "merchant",
                          "auction_crafting_materials": "ah", "resume_paused_execution": "account"}
CHARACTER_TOOLS = {2901, 4471, 5956, 6948}  # Mining Pick, Flint and Tinder, Hammer, Hearthstone
SCAN_COMMAND_CHARS = 200


def read_json(path):
    return json.loads(path.read_text())


def queue_file(session, checkpoint):
    path = (session / checkpoint.get("manual_queue_path", "manual-queue.json")).resolve()
    if not path.is_relative_to(session.resolve()):
        raise ValueError("Manual queue must be within the executor session")
    return path


def write_queue(path, queue):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
        try:
            if path.exists():
                os.fchmod(tmp.fileno(), stat.S_IMODE(path.stat().st_mode))
            json.dump(queue, tmp, indent=2, ensure_ascii=False)
            tmp.write("\n")
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def record_native_craft_idle(sessions, claim_id, observed_at, now):
    """Persist the executor's verified native idle observation for the matching queue."""
    from .executor_decision import KNOWN_IN_FLIGHT_QUEUE_STATES

    if not 0 < observed_at <= now:
        raise ValueError("The recorded idle time must be a completed observation")
    sessions = sessions.resolve()
    pointer = sessions / "current-executor-session.json"
    pointer_data = pointer.read_bytes()
    session = Path(json.loads(pointer_data)["session"]).resolve()
    if not session.is_relative_to(sessions):
        raise ValueError("Executor session is outside the trading sessions directory")
    path = session / "EXECUTOR_STATE.json"
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        original = path.read_bytes()
        state = json.loads(original)
        active = state.get("active_queue") if isinstance(state, dict) else None
        if (not isinstance(active, dict) or active.get("claim_id") != claim_id
                or state.get("active_claim_id") != claim_id
                or state.get("station") != "auction_house" or state.get("verified_station") != "auction_house"
                or state.get("queue_status") not in KNOWN_IN_FLIGHT_QUEUE_STATES | {"idle"}
                or active.get("status") not in KNOWN_IN_FLIGHT_QUEUE_STATES | {"completed"}
                or any(state.get(key) for key in ("native_trip_in_flight", "scan_in_flight", "owner_control"))):
            raise ValueError("The matching craft queue must be at the verified Auction House")
        for key in ("native_verified_at", "native_idle_verified_at"):
            prior = active.get(key)
            if type(prior) is int and observed_at < prior:
                raise ValueError("The idle observation predates the recorded craft queue")
        if pointer.read_bytes() != pointer_data or path.read_bytes() != original:
            raise ValueError("Executor state changed before the idle observation could be recorded")
        active.update(status="completed", native_idle_verified_at=observed_at)
        state.update(queue_status="idle", updated_at=now)
        write_queue(path, state)


def handoff_status(queue):
    handoff = queue.get("owner_handoff")
    if handoff is None:
        return {"phase": "unmanaged", "next_task": None}
    tasks = [t for t in queue["tasks"] if t.get("workflow_id") == handoff["workflow_id"]]
    task = next((t for t in tasks if t["status"] == "queued"), None)
    return {**handoff, "completed_steps": sum(t["status"] == "completed" for t in tasks),
            "next_task": task if handoff["phase"] == "cleaning" else None}


def record_pause(queue, checkpoint, now):
    receipt = checkpoint.get("pause_receipt") or {}
    paused_at = receipt.get("at")
    if (receipt.get("goal_controller") != "paused" or checkpoint.get("queue_status") != "idle"
            or checkpoint.get("native_trip_in_flight") or receipt.get("active_claim") != checkpoint.get("active_claim")
            or type(paused_at) is not int or not 0 < paused_at <= now):
        raise ValueError("Record a stopped executor, idle craft queue, and reconciled claim in the pause checkpoint first")
    previous = queue.get("owner_handoff")
    if previous and paused_at <= previous["paused_at"]:
        if paused_at == previous["paused_at"]:
            return
        raise ValueError("Pause checkpoint predates the current handoff")
    for task in queue["tasks"]:
        if previous and task.get("workflow_id") == previous["workflow_id"] and task["status"] == "queued":
            task.update(status="superseded", superseded_at=paused_at)
    queue["owner_handoff"] = {"phase": "owner", "workflow_id": f"owner_handoff_{paused_at}",
                              "paused_at": paused_at, "active_claim_at_pause": receipt.get("active_claim")}


def _new_tasks(steps, workflow, now):
    tasks = []
    for seq, (kind, station, scope) in enumerate(steps, 1):
        tasks.append({"id": f"{workflow}_{kind}", "workflow_id": workflow, "sequence": seq, "kind": kind,
                      "status": "queued", "priority": "high", "queued_at": now, "station": station,
                      "scope": scope, "depends_on": [tasks[-1]["id"]] if tasks else []})
    return tasks


def give_back(queue, now):
    handoff = queue.get("owner_handoff")
    if handoff is None:
        raise ValueError("No recorded owner takeover in this session")
    if handoff["phase"] != "owner":
        return
    if now < handoff["paused_at"]:
        raise ValueError("Handoff time predates the owner takeover")
    queue["tasks"][:0] = _new_tasks(STEPS, handoff["workflow_id"], now)
    handoff.update(phase="cleaning", given_at=now)


def recover_handback(queue, checkpoint, resumed_at, now):
    """Add the preflight to the already-authorized handback, keeping its receipt IDs."""
    pause = checkpoint.get("pause_receipt") or {}
    paused_at = pause.get("at")
    if type(paused_at) is not int or type(resumed_at) is not int or not 0 < paused_at < resumed_at <= now:
        raise ValueError("A matching pause and confirmed handback journal entry are required")
    existing = queue.get("owner_handoff")
    if existing:
        if existing.get("paused_at") != paused_at or existing["phase"] == "owner":
            raise ValueError("Recovery does not match the registered handback")
        if any(t.get("kind") == "reconcile_inventory" and t.get("workflow_id") == existing["workflow_id"]
               for t in queue["tasks"]):
            first = handoff_status(queue)["next_task"]
            if first and first["kind"] == "reconcile_inventory":
                existing["given_at"] = min(existing["given_at"], resumed_at)
            return
        workflow = existing["workflow_id"]
    else:
        cleanup = [t for t in queue["tasks"] if t.get("workflow_id", "").endswith(f"_{paused_at}")
                   and t.get("kind") == "bank_quest_items"]
        if len(cleanup) != 1:
            raise ValueError("No unique existing cleanup workflow for this handback")
        workflow = cleanup[0]["workflow_id"]
    tasks = _new_tasks(PREFLIGHT_STEPS, workflow, now)
    queue["tasks"][:0] = tasks
    prior = tasks[-1]["id"]
    for seq, task in enumerate((t for t in queue["tasks"][len(tasks):] if t.get("workflow_id") == workflow), 3):
        task.update(sequence=seq, depends_on=[prior])
        prior = task["id"]
    queue["owner_handoff"] = {"phase": "cleaning", "workflow_id": workflow, "paused_at": paused_at,
                              "given_at": resumed_at, "active_claim_at_pause": pause.get("active_claim")}


def verify_owner_take(session, queue, checkpoint, now):
    handoff = queue.get("owner_handoff") or {}
    receipt = checkpoint.get("pause_receipt") or {}
    if handoff.get("phase") == "owner" and handoff.get("paused_at") == receipt.get("at") and handoff.get("take_authority"):
        return handoff["take_authority"]
    after = max(handoff.get(key, 0) for key in ("paused_at", "given_at", "cancelled_at", "completed_at"))
    authority = owner_authority(session, "take", after, now)
    if type(receipt.get("at")) is not int or receipt["at"] * 1000 + 999 < authority["at_ms"]:
        raise ValueError("The executor pause receipt must follow the owner's request")
    return authority


def verify_owner_give(session, queue, now):
    handoff = queue.get("owner_handoff") or {}
    take = handoff.get("take_authority") or {}
    if take.get("action") != "take" or type(take.get("at_ms")) is not int or handoff.get("cancelled_at"):
        raise ValueError("There is no verified owner takeover to hand back")
    authority = owner_authority(session, "give", handoff["paused_at"], now)
    if authority["at_ms"] <= take["at_ms"] or authority["executor_thread_id"] != take.get("executor_thread_id"):
        raise ValueError("The owner handback must follow the verified takeover in the same executor chat")
    return authority


def record_step(queue, receipt, now, *, require_live=False):
    task_id = receipt.get("task_id")
    completed = next((t for t in queue["tasks"] if t["id"] == task_id and t["status"] == "completed"), None)
    if completed and completed.get("receipt") == receipt:
        return
    status = handoff_status(queue)
    task = status["next_task"]
    if not task or task["id"] != task_id:
        raise ValueError("Receipt must match the current queued handoff task")
    if task["kind"] in {step[0] for step in PREFLIGHT_STEPS}:
        raise ValueError("Use reconcile or verify-dashboard to verify the preflight from live evidence")
    observed_at = receipt.get("observed_at")
    minimum = status.get("last_observed_at", status["given_at"] + 1)
    if (type(observed_at) is not int or not minimum <= observed_at <= now
            or not isinstance(receipt.get("items"), list) or not isinstance(receipt.get("exceptions"), list)):
        raise ValueError("Receipt needs a fresh observed_at, itemized results, and an exceptions list")
    if require_live:
        kind = task["kind"]
        captures = task.get("live_captures", {})
        needed = CLEANUP_CAPTURE_PLACES[kind]
        verified = captures.get(needed, {}).get("bags_observed_at") == observed_at
        if (not verified and kind != "resume_paused_execution" and not receipt["items"]
                and not receipt.get("reserved_input_retrieval") and not receipt.get("reserved_claim_retrieval")):
            verified = captures.get("bags", {}).get("bags_observed_at") == observed_at
        if not verified:
            raise ValueError("Receipt must match the current task's live capture")
    _complete(queue, task, receipt, now)


def _complete(queue, task, receipt, now):
    task.update(status="completed", completed_at=now, receipt=receipt)
    handoff = queue["owner_handoff"]
    handoff["last_observed_at"] = receipt["observed_at"]
    if all(t["status"] == "completed" for t in queue["tasks"] if t.get("workflow_id") == task["workflow_id"]):
        handoff.update(phase="strategy", completed_at=now)


def reconcile_inventory(queue, db, cfg, now):
    status = handoff_status(queue)
    task = status["next_task"]
    if not task or task["kind"] != "reconcile_inventory":
        return status
    baseline = inventory_baseline(db, cfg, status["given_at"], now)
    if baseline["status"] != "reconciled":
        return {**baseline, "task_id": task["id"]}
    _complete(queue, task, {**baseline, "task_id": task["id"]}, now)
    return handoff_status(queue)


def verify_dashboard(queue, dashboard, now):
    status = handoff_status(queue)
    task = status["next_task"]
    if not task or task["kind"] != "verify_inventory_dashboard":
        return status
    inventory = dashboard.get("inventory", {})
    locations = inventory.get("locations", {})
    record = next(t["receipt"] for t in queue["tasks"] if t["workflow_id"] == task["workflow_id"]
                  and t["kind"] == "reconcile_inventory")
    stamps = {}
    for place, old in record["observations"].items():
        value = locations.get(place, {}).get("as_of")
        if not value:
            continue
        at = int(datetime.fromisoformat(value).timestamp())
        if old <= at <= now:
            stamps[place] = at
    missing = sorted(set(record["observations"]) - stamps.keys())
    published = inventory.get("handoff_observations") == record["observations"]
    if not inventory.get("available") or missing or not published:
        return {"status": "awaiting_dashboard", "task_id": task["id"], "missing": missing,
                "baseline_published": published}
    _complete(queue, task, {"task_id": task["id"], "observed_at": record["observed_at"],
                            "dashboard_observations": stamps, "verified_at": now}, now)
    return handoff_status(queue)


def claim_reserves(db, cfg):
    claim = db.execute(
        "SELECT id, report_ts FROM craft_execution_claims WHERE character=? AND house=? AND released_at IS NULL",
        (cfg["character"], cfg["house"]),
    ).fetchone()
    if not claim:
        return None, set()
    claim_id, report_ts = claim
    row = db.execute("SELECT payload FROM reports WHERE ts=?", (report_ts,)).fetchone()
    if not row:
        raise ValueError("Reconcile the active claim's original input and output IDs before cleanup")
    by_key = {plan["key"]: plan for plan in json.loads(row[0])["plan"]}
    members = craft_claim_ticket_keys(db, claim_id)
    reserved = set()
    for key in members:
        plan = by_key.get(key)
        if not plan or not isinstance(plan.get("inputs"), dict) or not plan.get("item"):
            raise ValueError("Reconcile the active claim's original input and output IDs before cleanup")
        reserved.update(int(item) for item in plan["inputs"])
        reserved.add(int(plan["item"]))
    return claim_id, reserved


def classify_stock(db, cfg, quantities, claim_items):
    quest = protected_items(db, cfg)
    held = CHARACTER_TOOLS | set(cfg.get("inventory_exclusions", ())) | claim_items
    groups = {kind: [] for kind, _, _ in CLEANUP_STEPS[:3]}
    groups["unknown_metadata"] = []
    for item, quantity in sorted(quantities.items()):
        if not quantity or item in held:
            continue
        metadata = db.execute(
            "SELECT name, quality, vendor, class, bind_type FROM items WHERE item=?", (item,),
        ).fetchone()
        name, quality, vendor, category, binding = metadata or (None, None, None, None, None)
        row = {"item": item, "quantity": quantity, "name": name}
        if item in quest:
            groups["bank_quest_items"].append(row)
        elif quality == 0 and vendor and vendor > 0:
            groups["vendor_junk"].append({**row, "vendor_unit_copper": int(vendor)})
        elif category in (5, 7) and binding == 0 and quality is not None and quality > 0:
            groups["auction_crafting_materials"].append(row)
        elif metadata is None or category is None or quality is None:
            groups["unknown_metadata"].append(row)
    return groups


def scan_commands(items):
    commands = []
    command = "/wqscan"
    for row in items:
        word = f" {row['item']}"
        if len(command) + len(word) > SCAN_COMMAND_CHARS or command.count(" ") >= 25:
            commands.append(command)
            command = "/wqscan"
        command += word
    return commands + [command] if items else commands


def live_handoff_enabled(cfg):
    return all(cfg.get(flag) for flag in (
        "executor_live_handoff_enabled", "executor_live_bags_enabled", "executor_live_bank_enabled",
        "executor_live_mail_enabled", "executor_live_owned_enabled", "executor_live_ledger_enabled",
        "executor_live_auction_journal_enabled", "executor_live_quote_enabled",
    ))


def handoff_capture_step(handoff, place, now, station, *, scan=None):
    target = HANDOFF_CAPTURE_STATIONS[place] or station
    task = handoff["next_task"]
    result = {
        "place": place, "station": target,
        "command_argv": ["./wowq", "collect", "--receipt", "--station", target,
                         "--handoff-task", task["id"], "--handoff-place", place],
    }
    if task["kind"] == "reconcile_inventory" or scan:
        result["command_argv"].extend(["--handoff-after", str(max(handoff["given_at"] + 1, now))])
    if place in HANDOFF_CAPTURE_WINDOWS:
        result["window"] = HANDOFF_CAPTURE_WINDOWS[place]
    if scan:
        result["game_command"] = scan
        for item in scan.split()[1:]:
            result["command_argv"].extend(["--scan-item", item])
    elif place in ("ah", "ah_neutral", "merchant"):
        result["game_command"] = "/wqcheckpoint"
    elif place == "account":
        result["game_command"] = "/wqcheckpoint ledger"
    if task["kind"] != "reconcile_inventory" and not scan and result.get("game_command"):
        result["capture_order"] = "Start command_argv after the action, then run game_command while the collector waits."
    return result


def current_queue_path():
    session = Path(read_json(SESSIONS / "current-executor-session.json")["session"])
    checkpoint = read_json(session / "EXECUTOR_STATE.json")
    return queue_file(session, checkpoint)


def live_capture_authority(queue, task_id, after, now, *, place=None):
    state = handoff_status(queue)
    task = state["next_task"]
    if (state["phase"] != "cleaning" or not task or task["id"] != task_id
            or not state["given_at"] < after <= now):
        raise ValueError("Live capture requires the current post-handback inventory task")
    kind = task["kind"]
    if kind == "reconcile_inventory":
        allowed = BASELINE_CAPTURE_PLACES
    elif kind == "auction_crafting_materials":
        allowed = ("bags", "ah", "quote")
    elif kind in CLEANUP_CAPTURE_PLACES:
        allowed = ("bags", CLEANUP_CAPTURE_PLACES[kind])
    else:
        allowed = ()
    if (place not in allowed and not (place is None and kind == "reconcile_inventory")
            or kind != "reconcile_inventory" and after < state.get("last_observed_at", 0)):
        raise ValueError("Live capture is not valid for this handback step")
    return state


def inventory_plan(db, cfg, handoff, now):
    task = handoff["next_task"]
    kind = task["kind"]
    if kind == "reconcile_inventory":
        baseline = inventory_baseline(db, cfg, handoff["given_at"], now)
        if live_handoff_enabled(cfg):
            missing = baseline.get("missing", {})
            visits = [place for place in missing if place != "bags"] or list(missing)
            baseline["capture_steps"] = [handoff_capture_step(handoff, place, now, "unknown") for place in visits]
        return {**baseline, "task_id": task["id"]}
    if kind == "verify_inventory_dashboard":
        return {"status": "verify_dashboard", "task_id": task["id"]}
    live = live_handoff_enabled(cfg)
    capture = {"capture_bags": handoff_capture_step(handoff, "bags", now, "unknown")} if live else {}
    cutoff = max(handoff["given_at"], handoff.get("last_observed_at", 0) - 1)
    stock = verified_bag_stock(saved(db), cfg["character"], now,
                               maximum_age_seconds=int(cfg.get("max_depth_age_minutes", 15) * 60),
                               required_after=cutoff, cfg=cfg)
    if stock["status"] != "VERIFIED":
        return {"status": "capture_bags", "task_id": task["id"], "blockers": stock["blockers"], **capture}
    plan = {"status": "ready", "task_id": task["id"], "kind": kind,
            "observed_at": stock["observed_at"], "items": [], **capture}
    if live:
        plan["after_action_capture"] = handoff_capture_step(handoff, CLEANUP_CAPTURE_PLACES[kind], now, "unknown")
    if kind == "resume_paused_execution":
        return plan
    claim, reserved = claim_reserves(db, cfg)
    groups = classify_stock(db, cfg, stock["quantities"], reserved)
    plan.update(active_claim=claim, reserved_claim_items=sorted(reserved), items=groups[kind],
                unknown_metadata=groups["unknown_metadata"])
    if kind == "auction_crafting_materials":
        scans = scan_commands(plan["items"])
        if live:
            plan["quote_passes"] = [handoff_capture_step(handoff, "quote", now, "auction_house", scan=scan)
                                    for scan in scans]
        else:
            plan["game_commands"] = scans
    return plan


def scheduler_task(db, cfg, now, station):
    try:
        state = handoff_status(read_json(current_queue_path()))
    except FileNotFoundError:
        return None
    if state["phase"] == "owner":
        return {"kind": "owner_control", "station": None, "reason": "The owner is playing."}
    task = state["next_task"]
    if task is None:
        return None
    kind = task["kind"]
    destination = task.get("station")
    reason = task["scope"]
    checks = ["Follow the WowQuant executor handoff skill and record this queued step before ordinary scheduling."]
    live_step = {}
    if kind == "reconcile_inventory":
        missing = inventory_plan(db, cfg, state, now).get("missing", {})
        fixed = {place: HANDOFF_CAPTURE_STATIONS[place] for place in missing if place != "bags"}
        place = next((place for place, target in fixed.items() if station != "unknown" and station == target),
                     next(iter(fixed), None))
        destination = fixed.get(place)
        reason = ("Post-handoff inventory needs " + ", ".join(missing) + ".") if missing else reason
        if live_handoff_enabled(cfg):
            if missing:
                live_step = handoff_capture_step(state, place or "bags", now, station)
                if live_step.get("window"):
                    checks.append("Open the requested window, run game_command when present, then run command_argv.")
                else:
                    checks.append("Run command_argv for the final live bag capture.")
            else:
                live_step["command_argv"] = ["./.venv/bin/python", "-m", "wowquant.executor_handoff", "reconcile"]
        else:
            checks.append("Run the handoff plan command for missing observations, then reconcile to record the baseline.")
    elif kind == "verify_inventory_dashboard":
        checks.append("Run the handoff verify-dashboard command after the published dashboard catches up.")
        if live_handoff_enabled(cfg):
            live_step["command_argv"] = ["./.venv/bin/python", "-m", "wowquant.executor_handoff", "verify-dashboard"]
    elif live_handoff_enabled(cfg) and kind in CLEANUP_CAPTURE_PLACES:
        live_step["command_argv"] = ["./.venv/bin/python", "-m", "wowquant.executor_handoff", "plan"]
        checks.append("Use the current plan and its live capture commands for this step.")
    if destination not in {"bank", "mailbox", "auction_house"}:
        destination = None
    result = {**live_step, "kind": kind, "station": destination, "reason": reason, "checks": checks, "task_id": task["id"]}
    if destination and station not in {"unknown", destination}:
        stop = "mailbox" if {station, destination} == {"forge", "bank"} else destination
        result["navigate_argv"] = ["./wowq", "navigate", station, stop]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, help="Session directory, defaults to the current executor session")
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("take", "give", "status", "plan", "reconcile", "verify-dashboard"):
        sub.add_parser(action)
    sub.add_parser("recover-current").add_argument(
        "--resumed-at", type=int, help="Unix timestamp of the direct owner handback message",
    )
    sub.add_parser("record").add_argument("receipt", type=Path)
    args = parser.parse_args(argv)
    try:
        session = args.session or Path(read_json(SESSIONS / "current-executor-session.json")["session"])
        checkpoint = read_json(session / "EXECUTOR_STATE.json")
        path = queue_file(session, checkpoint)
        now = int(time.time())
        if args.action in ("status", "plan"):
            result = handoff_status(read_json(path)) if path.exists() else {"phase": "unmanaged", "next_task": None}
            if args.action == "plan" and result["next_task"]:
                uri = (ROOT / "data/research.sqlite3").as_uri() + "?mode=ro"
                with closing(sqlite3.connect(uri, uri=True)) as db:
                    db.execute("BEGIN")
                    result = inventory_plan(db, config(), result, now)
        else:
            with path.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                queue = read_json(path) if path.exists() else {"schema": QUEUE_SCHEMA, "tasks": []}
                if queue.get("schema") != QUEUE_SCHEMA:
                    raise ValueError("Unknown manual queue schema")
                if args.action == "take":
                    checkpoint = read_json(session / "EXECUTOR_STATE.json")
                    authority = verify_owner_take(session, queue, checkpoint, now)
                    record_pause(queue, checkpoint, now)
                    queue["owner_handoff"]["take_authority"] = authority
                elif args.action == "give":
                    if handoff_status(queue)["phase"] == "owner":
                        authority = verify_owner_give(session, queue, now)
                        give_back(queue, now)
                        queue["owner_handoff"]["give_authority"] = authority
                    else:
                        give_back(queue, now)
                elif args.action == "recover-current":
                    authority = verify_owner_give(session, queue, now)
                    taken = queue["owner_handoff"]["take_authority"]
                    given_at = authority["at_ms"] // 1000
                    if args.resumed_at is not None and args.resumed_at != given_at:
                        raise ValueError("Recovery timestamp must match the direct owner handback message")
                    recover_handback(queue, checkpoint, given_at, now)
                    queue["owner_handoff"].update(take_authority=taken, give_authority=authority)
                elif args.action == "reconcile":
                    uri = (ROOT / "data/research.sqlite3").as_uri() + "?mode=ro"
                    with closing(sqlite3.connect(uri, uri=True)) as db:
                        db.execute("BEGIN")
                        result = reconcile_inventory(queue, db, config(), now)
                elif args.action == "verify-dashboard":
                    result = handoff_status(queue)
                    if (result["next_task"] or {}).get("kind") == "verify_inventory_dashboard":
                        request = Request(DASHBOARD_URL, headers={"Accept": "application/json",
                                                                  "User-Agent": "WowQuant-Handoff/1.0"})
                        with urlopen(request, timeout=8) as response:
                            result = verify_dashboard(queue, json.load(response), int(time.time()))
                else:
                    record_step(queue, read_json(args.receipt), now, require_live=live_handoff_enabled(config()))
                write_queue(path, queue)
                if args.action not in ("reconcile", "verify-dashboard"):
                    result = handoff_status(queue)
    except (OSError, ValueError, sqlite3.Error, KeyError) as exc:
        parser.exit(2, f"handoff: {exc}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
