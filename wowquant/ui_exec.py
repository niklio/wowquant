"""Atomic, low-latency UI + harness execution helpers for the wowquant executor.

Collapses repetitive multi-turn UI + collect + journal + checkpoint loops into
single synchronous CLI calls (typically 3-9s) to eliminate LLM round-trip and
background-task overhead.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .store import ROOT

DRIVER_PATH = ROOT / "tools" / "wow_driver"
WOWQ_BIN = [sys.executable, "-m", "wowquant"]
JOURNAL_PATH = Path(
    os.environ.get(
        "WOWQUANT_JOURNAL_PATH",
        str(ROOT / "data" / "trading-sessions" / "current" / "journal.jsonl"),
    )
)

# Verified 1600x928 WoW Forever AH Sell tab coordinates
DURATION_Y = {2: 445, 8: 463, 24: 481}


def _run_driver(actions: list[str]) -> dict:
    if not DRIVER_PATH.exists():
        raise FileNotFoundError(f"Missing wow_driver binary at {DRIVER_PATH}")
    proc = subprocess.run(
        [str(DRIVER_PATH), *actions],
        text=True,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"wow_driver failed ({proc.returncode}): {proc.stderr.strip()}")
    out = proc.stdout.strip()
    try:
        return json.loads(out) if out else {"ok": True}
    except json.JSONDecodeError:
        return {"ok": True, "raw": out}


def send_chat(command: str, *, unfocus: bool = True) -> dict:
    """Send a WoW slash command deterministically whether chat is open or closed.

    Clicks neutral frame area (410, 85) to unfocus any AH/input EditBox without
    pressing Escape (which would close AH/mailbox/vendor), then presses `/` to
    open/focus chat, selects all, clears, pastes the full command, and presses Enter.
    """
    actions: list[str] = []
    if unfocus:
        actions.extend(["click", "410", "85", "sleep", "120"])
    actions.extend([
        "key", "/", "sleep", "100",
        "key", "cmd+a", "key", "backspace",
        "paste", command, "sleep", "100",
        "key", "return",
    ])
    return _run_driver(actions)


def _run_wowq(argv: list[str], *, timeout: int = 60) -> dict:
    try:
        proc = subprocess.run(
            [*WOWQ_BIN, *argv],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {"returncode": 124, "data": {"status": "timeout", "argv": argv}, "stderr": f"Timed out after {timeout}s"}
    stdout = proc.stdout.strip()
    parsed = None
    if stdout:
        # Take the last JSON object line if multiple lines were emitted
        for line in reversed(stdout.splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    parsed = json.loads(line)
                    break
                except json.JSONDecodeError:
                    pass
        if parsed is None:
            try:
                parsed = json.loads(stdout)
            except json.JSONDecodeError:
                parsed = {"raw_stdout": stdout[-1000:]}
    else:
        parsed = {}
    return {
        "returncode": proc.returncode,
        "data": parsed,
        **({"stderr": proc.stderr.strip()[-500:]} if proc.stderr.strip() else {}),
    }


def _cmd_chat(args: argparse.Namespace) -> int:
    res = send_chat(args.command, unfocus=not args.no_unfocus)
    print(json.dumps({"schema": "wowquant.ui_chat.v1", "ok": True, "command": args.command, "driver": res}))
    return 0


def _latest_bag_checkpoint_ts() -> int | None:
    from .craft_execution import DEFAULT_PASSIVE_CHARACTER_STATE
    try:
        wire = json.loads(Path(DEFAULT_PASSIVE_CHARACTER_STATE).read_bytes()).get("bags_checkpoint_v1")
        if isinstance(wire, str):
            parts = wire.split("|")
            if len(parts) >= 6 and parts[5].isdigit():
                return int(parts[5])
    except Exception:
        pass
    return None


def _cmd_scan(args: argparse.Namespace) -> int:
    now = int(time.time())
    items_str = " ".join(str(i) for i in args.items)
    send_chat(f"/wqscan {items_str}", unfocus=not args.no_unfocus)

    # 1. Always ingest the commodity scan first (lands in ~1-2s, never thrown away by bag timeout).
    scan_argv = ["collect", "--receipt", "--station", args.station, "--live-scan-after", str(now)]
    for item in args.items:
        scan_argv.extend(["--scan-item", str(item)])
    scan_res = _run_wowq(scan_argv, timeout=30)

    out = {
        "schema": "wowquant.ui_scan.v1",
        "ui_version": "v2.4 (post-commit 1-shot verified live + 60s confirm timeout + safe timeout handling)",
        "started_at": now,
        "items": args.items,
        "scan_collect": scan_res["data"],
        "returncode": scan_res["returncode"],
    }
    if isinstance(scan_res["data"], dict) and "next_step" in scan_res["data"]:
        out["next_step"] = scan_res["data"]["next_step"]

    # 2. If --bags requested, use recent bags_checkpoint_v1 (within 8s) for instant ingest, else wait.
    if args.bags:
        latest_bag_ts = _latest_bag_checkpoint_ts()
        bag_after = latest_bag_ts if (latest_bag_ts and now - latest_bag_ts <= 8) else now
        bag_res = _run_wowq(
            ["collect", "--receipt", "--station", args.station, "--live-bags-after", str(bag_after)],
            timeout=20,
        )
        out["bags_collect"] = bag_res["data"]
        if isinstance(bag_res["data"], dict) and "next_step" in bag_res["data"]:
            out["next_step"] = bag_res["data"]["next_step"]

    # 3. If --owned requested, trigger GetOwnerAuctionItems() and collect immediately.
    if args.owned:
        owned_after = int(time.time())
        send_chat("/run GetOwnerAuctionItems()", unfocus=False)
        owned_res = _run_wowq(
            ["collect", "--receipt", "--station", args.station, "--live-owned-after", str(owned_after)],
            timeout=20,
        )
        out["owned_collect"] = owned_res["data"]
        if isinstance(owned_res["data"], dict) and "next_step" in owned_res["data"]:
            out["next_step"] = owned_res["data"]["next_step"]

    print(json.dumps(out))
    return 0 if scan_res["returncode"] == 0 else scan_res["returncode"]


def _cmd_checkpoint(args: argparse.Namespace) -> int:
    now = int(time.time())
    send_chat("/wqcheckpoint ledger", unfocus=not args.no_unfocus)
    collect_argv = ["collect", "--receipt", "--station", args.station]
    if args.live_post_after is not None and args.confirm_post:
        collect_argv.extend(["--live-post-after", str(args.live_post_after), "--confirm-post", *args.confirm_post])
    elif args.confirm_cancel is not None:
        collect_argv.extend(["--live-owned-after", str(args.after or now), "--confirm-cancel", str(args.confirm_cancel)])
    else:
        collect_argv.extend(["--live-ledger-after", str(args.after or now)])
    res = _run_wowq(collect_argv, timeout=30)
    print(json.dumps({
        "schema": "wowquant.ui_checkpoint.v1",
        "started_at": now,
        "collect": res["data"],
        "returncode": res["returncode"],
    }))
    return res["returncode"]


def _append_journal_post(entry: dict) -> None:
    JOURNAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with JOURNAL_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, separators=(", ", ": ")) + "\n")


def _has_created_auction_after(after: int) -> bool:
    """Return True if passive wallet telemetry shows an auction created at/after `after`."""
    from .craft_execution import DEFAULT_PASSIVE_CHARACTER_STATE
    try:
        wire = json.loads(Path(DEFAULT_PASSIVE_CHARACTER_STATE).read_bytes()).get("wallet")
        if isinstance(wire, str):
            parts = wire.split("|")
            if len(parts) >= 8 and parts[7]:
                for entry in parts[7].split(";"):
                    _, _, ts = entry.partition(",")
                    if ts.isdigit() and int(ts) >= after:
                        return True
    except Exception:
        pass
    return False


def _wait_for_created_signal(after: int, timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if _has_created_auction_after(after):
            return True
        time.sleep(0.25)
    return _has_created_auction_after(after)


def _cmd_post_commit(args: argparse.Namespace) -> int:
    after = args.after or int(time.time())
    if not args.no_ui:
        dur_y = DURATION_Y[args.hours]
        gold = args.unit_price // 10000
        silver = (args.unit_price % 10000) // 100
        copper = args.unit_price % 100
        actions = [
            "click", "925", "85", "sleep", "500",
            "click", "411", "120", "sleep", "250",
            "key", "cmd+a", "key", "backspace", "paste", args.name, "sleep", "550",
            "click", "372", "175", "sleep", "450",
        ]
        if gold > 0:
            actions.extend(["click", "1220", "379", "sleep", "150", "key", "cmd+a", "key", "backspace", "paste", str(gold), "sleep", "120"])
        if gold > 0 or silver > 0:
            actions.extend(["click", "1270", "379", "sleep", "150", "key", "cmd+a", "key", "backspace", "paste", str(silver), "sleep", "120"])
        actions.extend([
            "click", "1320", "379", "sleep", "180",
            "key", "cmd+a", "key", "backspace", "paste", str(copper), "sleep", "150",
            "click", "1167", "408", "sleep", "180",
            "key", "cmd+a", "key", "backspace", "paste", str(args.quantity), "sleep", "150",
            "click", "1318", "408", "sleep", "250",
            "click", "1360", str(dur_y), "sleep", "250",
            "click", "1135", "566", "sleep", "1200",
            "click", "1135", "566",
        ])
        _run_driver(actions)
        # Fast-path: if modal opened on click 1 and confirmed on click 2, signal lands in ~1-3s.
        # Slow-path: if Forever Profiteer was still price-checking bag items, click 2 opened the modal;
        # wait for price check and safely send one final confirm click ONLY if no auction was created yet.
        if not _wait_for_created_signal(after, 3.5):
            if not _wait_for_created_signal(after, 3.0):
                _run_driver(["click", "1135", "566"])
                _wait_for_created_signal(after, 3.0)

    queued_craft = None
    if args.queue_craft:
        prof, recipe, count = args.queue_craft
        queued_craft = _start_craft_wave(prof, int(recipe), int(count))

    # Observe listing
    obs_argv = [
        "post-observe",
        "--quantity", str(args.quantity),
        "--unit-price", str(args.unit_price),
        "--hours", str(args.hours),
        "--after", str(after),
        "--wallet-before", str(args.wallet_before),
        "--deposit-cap", str(args.deposit_cap),
        "--wait-seconds", str(args.wait_seconds),
    ]
    if args.claim_id:
        obs_argv.extend(["--claim-id", args.claim_id, "--ticket", args.ticket])
    else:
        obs_argv.extend(["--item", str(args.item), "--before", str(args.before)])

    obs_res = _run_wowq(obs_argv, timeout=max(35, args.wait_seconds + 20))
    obs = obs_res["data"] if isinstance(obs_res["data"], dict) else {}
    if obs.get("status") != "listing_observed":
        print(json.dumps({
            "schema": "wowquant.ui_post_commit.v1",
            "status": obs.get("status", "observe_failed"),
            "post_observe": obs,
        }))
        return 1

    auction_id = obs["auction_id"]
    listed_at = obs["listed_at"]
    wallet_after = obs["wallet_copper"]
    deposit_copper = max(0, args.wallet_before - wallet_after)

    journal_entry = {
        "at": listed_at,
        "event": "post_auction",
        **({"claim_id": args.claim_id} if args.claim_id else {}),
        "item": args.item,
        "name": args.name,
        "auction_id": auction_id,
        "quantity": args.quantity,
        "unit_price_copper": args.unit_price,
        "listing_hours": args.hours,
        "deposit_copper": deposit_copper,
        "wallet_after": wallet_after,
    }
    _append_journal_post(journal_entry)

    # Send /wqcheckpoint ledger and confirm post in one shot
    send_chat("/wqcheckpoint ledger", unfocus=True)
    confirm_argv = [
        "collect", "--receipt", "--station", "auction_house",
        "--live-post-after", str(after),
        "--confirm-post",
        str(auction_id), str(args.item), str(args.quantity), str(args.unit_price),
        str(listed_at), str(args.wallet_before), str(wallet_after),
    ]
    confirm_res = _run_wowq(confirm_argv, timeout=60)
    confirm_data = confirm_res["data"] if isinstance(confirm_res["data"], dict) else {}

    released = None
    if args.auto_release and args.claim_id:
        rel_res = _run_wowq(
            ["craft-release", "--claim-id", args.claim_id, "--receipt", "--station", "auction_house"],
            timeout=20,
        )
        released = rel_res["data"]

    out = {
        "schema": "wowquant.ui_post_commit.v1",
        "status": "committed" if confirm_res["returncode"] == 0 else "journaled_confirm_pending",
        "auction_id": auction_id,
        "listed_at": listed_at,
        "wallet_after": wallet_after,
        "deposit_copper": deposit_copper,
        "journal_logged": True,
        "confirm_collect": confirm_data,
        **({"craft_release": released} if released is not None else {}),
        **({"queued_craft": queued_craft} if queued_craft is not None else {}),
    }
    if isinstance(released, dict) and "next_step" in released:
        out["next_step"] = released["next_step"]
    elif isinstance(confirm_data, dict) and "next_step" in confirm_data:
        out["next_step"] = confirm_data["next_step"]
    print(json.dumps(out))
    return 0


def _start_craft_wave(profession: str, recipe: int, count: int) -> dict:
    """Open profession window and queue CraftRecipe(recipe, count) deterministically."""
    send_chat(f'/run CastSpellByName("{profession}")', unfocus=True)
    time.sleep(0.55)
    send_chat(f"/run C_TradeSkillUI.CraftRecipe({recipe}, {count})", unfocus=False)
    return {"profession": profession, "recipe": recipe, "count": count, "started_at": int(time.time())}


def _cmd_craft(args: argparse.Namespace) -> int:
    res = _start_craft_wave(args.profession, args.recipe, args.count)
    print(json.dumps({"schema": "wowquant.ui_craft.v1", "ok": True, **res}))
    return 0


def _cmd_mail_gold(args: argparse.Namespace) -> int:
    """Open mailbox (optional), prepare pickup, click Gold only, confirm, and journal in 1 shot."""
    now = int(time.time())
    if args.open_mailbox:
        _run_driver(["rclick", "805", "442", "sleep", "1600"])
    prep_argv = [
        "collect", "--receipt", "--station", "mailbox",
        "--live-mail-after", str(args.after or now),
        "--prepare-mail-pickup", "proceeds",
        "--mail-copper-cap", str(args.copper_cap),
        "--mail-copper-min", str(args.copper_min),
    ]
    prep_res = _run_wowq(prep_argv, timeout=30)
    prep = prep_res["data"] if isinstance(prep_res["data"], dict) else {}
    token = (prep.get("mail_pickup") or {}).get("token") or prep.get("token")
    if not token:
        print(json.dumps({
            "schema": "wowquant.ui_mail_gold.v1",
            "status": "prepare_failed",
            "prepare": prep,
        }))
        return 1

    # Click Gold only (410, 211) twice with short settle to sweep all proceeds pages
    _run_driver(["click", "410", "211", "sleep", "3500", "click", "410", "211", "sleep", "1500"])
    send_chat("/wqcheckpoint ledger", unfocus=False)
    conf_res = _run_wowq(
        ["collect", "--receipt", "--station", "mailbox", "--confirm-mail-pickup", str(token)],
        timeout=30,
    )
    conf = conf_res["data"] if isinstance(conf_res["data"], dict) else {}
    out = {
        "schema": "wowquant.ui_mail_gold.v1",
        "status": "confirmed" if conf_res["returncode"] == 0 else "confirm_pending",
        "token": token,
        "confirm": conf,
    }
    if isinstance(conf, dict) and "next_step" in conf:
        out["next_step"] = conf["next_step"]
    print(json.dumps(out))
    return conf_res["returncode"]


def _cmd_go(args: argparse.Namespace) -> int:
    """Close current station UI, navigate, auto-run start_recovery if emitted, and open target UI."""
    src = args.source.lower()
    dst = args.destination.lower()
    if not args.no_close:
        if src in ("auction_house", "ah"):
            _run_driver(["click", "1346", "55", "sleep", "300"])
        elif src in ("mailbox", "mail"):
            _run_driver(["key", "escape", "sleep", "250", "key", "escape", "sleep", "250"])

    def run_nav(argv: list[str]) -> tuple[int, list[dict]]:
        proc = subprocess.run(argv, cwd=ROOT, text=True, capture_output=True, check=False)
        events = []
        for line in (proc.stdout or "").splitlines():
            line = line.strip()
            if line.startswith("{"):
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
        return proc.returncode, events

    nav_argv = [*WOWQ_BIN, "navigate", args.source, args.destination]
    rc, events = run_nav(nav_argv)
    recovered = False
    if rc != 0:
        # Look for start_recovery.navigate_argv in emitted JSON events
        recovery_argv = None
        for ev in reversed(events):
            sr = ev.get("start_recovery")
            if isinstance(sr, dict) and isinstance(sr.get("navigate_argv"), list) and sr["navigate_argv"]:
                recovery_argv = sr["navigate_argv"]
                break
        if recovery_argv:
            # Replace leading ./wowq with WOWQ_BIN
            if recovery_argv[:1] == ["./wowq"]:
                recovery_argv = [*WOWQ_BIN, *recovery_argv[1:]]
            rc, rec_events = run_nav(recovery_argv)
            events.extend(rec_events)
            recovered = (rc == 0)

    opened_ui = False
    if rc == 0 and not args.no_open:
        if dst in ("auction_house", "ah"):
            _run_driver(["key", "f10", "sleep", "1200"])
            opened_ui = True
        elif dst in ("mailbox", "mail"):
            _run_driver(["rclick", "805", "442", "sleep", "1500"])
            opened_ui = True

    arrived = next((ev for ev in reversed(events) if ev.get("event") == "station_route_arrived"), None)
    last_err = next((ev for ev in reversed(events) if ev.get("event") == "station_route_error"), None)
    print(json.dumps({
        "schema": "wowquant.ui_go.v1",
        "ok": rc == 0,
        "from": args.source,
        "to": args.destination,
        "auto_recovered": recovered,
        "opened_ui": opened_ui,
        **({"arrived": arrived} if arrived else {}),
        **({"error": last_err} if rc != 0 and last_err else {}),
    }))
    return rc


def _cmd_relog(args: argparse.Namespace) -> int:
    """Fast 1-shot /logout -> Enter World -> close menus -> open Jaxon (clears stuck AH throttle)."""
    send_chat("/logout", unfocus=True)
    _run_driver([
        "sleep", "4500",
        "dclick", "1350", "235", "sleep", "8500",
        "key", "escape", "sleep", "250",
        "key", "escape", "sleep", "250",
    ])
    if args.open_ah:
        _run_driver(["key", "f10", "sleep", "1200"])
    print(json.dumps({"schema": "wowquant.ui_relog.v1", "ok": True, "opened_ah": bool(args.open_ah)}))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="./wowq ui", description="Atomic UI + harness execution commands")
    sub = parser.add_subparsers(dest="action", required=True)

    p_chat = sub.add_parser("chat", help="Send a slash command to WoW chat deterministically")
    p_chat.add_argument("command")
    p_chat.add_argument("--no-unfocus", action="store_true")
    p_chat.set_defaults(func=_cmd_chat)

    p_scan = sub.add_parser("scan", help="Send /wqscan (+ optional owned refresh) and collect immediately")
    p_scan.add_argument("--items", type=int, nargs="+", required=True)
    p_scan.add_argument("--bags", action="store_true")
    p_scan.add_argument("--owned", action="store_true")
    p_scan.add_argument("--station", default="auction_house")
    p_scan.add_argument("--no-unfocus", action="store_true")
    p_scan.set_defaults(func=_cmd_scan)

    p_cp = sub.add_parser("checkpoint", help="Send /wqcheckpoint ledger and collect immediately")
    p_cp.add_argument("--station", default="auction_house")
    p_cp.add_argument("--after", type=int, default=None)
    p_cp.add_argument("--live-post-after", type=int, default=None)
    p_cp.add_argument("--confirm-post", nargs=7, default=None)
    p_cp.add_argument("--confirm-cancel", type=int, default=None)
    p_cp.add_argument("--no-unfocus", action="store_true")
    p_cp.set_defaults(func=_cmd_checkpoint)

    p_post = sub.add_parser("post-commit", help="Post auction, observe, log journal, /wqcheckpoint ledger, and confirm in 1 call")
    p_post.add_argument("--claim-id", default=None)
    p_post.add_argument("--ticket", default=None)
    p_post.add_argument("--item", type=int, required=True)
    p_post.add_argument("--name", required=True)
    p_post.add_argument("--quantity", type=int, required=True)
    p_post.add_argument("--unit-price", type=int, required=True)
    p_post.add_argument("--hours", type=int, choices=(2, 8, 24), required=True)
    p_post.add_argument("--wallet-before", type=int, required=True)
    p_post.add_argument("--deposit-cap", type=int, required=True)
    p_post.add_argument("--after", type=int, default=None)
    p_post.add_argument("--before", type=int, default=None)
    p_post.add_argument("--wait-seconds", type=int, default=15)
    p_post.add_argument("--no-ui", action="store_true", help="Skip UI clicks; only observe, journal, checkpoint, confirm")
    p_post.add_argument("--auto-release", action="store_true", help="Also run craft-release after committing")
    p_post.add_argument("--queue-craft", nargs=3, metavar=("PROFESSION", "RECIPE_ID", "COUNT"), default=None,
                        help="Immediately start the next craft wave after committing (e.g. Cooking 1229737 60)")
    p_post.set_defaults(func=_cmd_post_commit)

    p_craft = sub.add_parser("craft", help="Open profession and start C_TradeSkillUI.CraftRecipe(recipe, count) in 1 call")
    p_craft.add_argument("--profession", required=True)
    p_craft.add_argument("--recipe", type=int, required=True)
    p_craft.add_argument("--count", type=int, required=True)
    p_craft.set_defaults(func=_cmd_craft)

    p_mail = sub.add_parser("mail-gold", help="Prepare, click Gold only, checkpoint, and confirm mail proceeds in 1 call")
    p_mail.add_argument("--copper-cap", type=int, required=True)
    p_mail.add_argument("--copper-min", type=int, default=0)
    p_mail.add_argument("--after", type=int, default=None)
    p_mail.add_argument("--open-mailbox", action="store_true", help="Right-click mailbox (805,442) first")
    p_mail.set_defaults(func=_cmd_mail_gold)

    p_relog = sub.add_parser("relog", help="1-shot /logout -> Enter World to clear stuck AH throttle")
    p_relog.add_argument("--open-ah", action="store_true", help="Press F10 after relog to open Auctioneer Jaxon")
    p_relog.set_defaults(func=_cmd_relog)

    p_go = sub.add_parser("go", help="Close UI, navigate, auto-recover start refusal, and open destination UI in 1 call")
    p_go.add_argument("source")
    p_go.add_argument("destination")
    p_go.add_argument("--no-close", action="store_true")
    p_go.add_argument("--no-open", action="store_true")
    p_go.set_defaults(func=_cmd_go)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
