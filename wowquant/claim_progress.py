"""A read-only progress receipt for a recently released craft claim."""
from collections import Counter
import json

from .character_identity import query_ledger_rows
from .ingredient_stock import verified_bag_stock
from .next_task import _Decision
from .store import craft_claim_orders, craft_claim_ticket_keys


def released_claim_progress(db, cfg, claim_id, now):
    receipt = {
        "schema": "wowquant.released_claim_progress.v1", "claim_id": claim_id,
        "as_of": now, "trading_authorized": False, "orders": [],
    }

    def hold(reason):
        return {**receipt, "status": "unverified", "reason": reason}

    row = db.execute(
        """SELECT id, report_ts, ticket_key, claimed_at, released_at
             FROM craft_execution_claims WHERE id=? AND character=? AND house=?""",
        (claim_id, cfg["character"], cfg["house"]),
    ).fetchone()
    if row is None or row["released_at"] is None:
        return hold("No matching released claim for this character and auction house.")
    claim = dict(row)
    released_at = claim["released_at"]
    receipt["released_at"] = released_at
    max_age = int(cfg["max_depth_age_minutes"] * 60)
    if not 0 <= now - released_at <= max_age:
        return hold("The claim release is outside the fresh reconciliation window.")
    later_claim = db.execute(
        """SELECT 1 FROM craft_execution_claims
            WHERE id<>? AND character=? AND house=? AND claimed_at BETWEEN ? AND ? LIMIT 1""",
        (claim_id, cfg["character"], cfg["house"], released_at, now),
    ).fetchone()
    if later_claim:
        return hold("A later claim has taken over the inventory.")

    persisted = craft_claim_orders(db, claim_id)
    keys = craft_claim_ticket_keys(db, claim_id)
    if not keys or any(key not in persisted for key in keys):
        return hold("The original order baselines are incomplete.")
    items = Counter(persisted[key]["item"] for key in keys)
    archived = db.execute(
        """SELECT payload FROM personal_history WHERE source='account' AND observed_at<=?
             ORDER BY observed_at DESC, rowid DESC LIMIT 1""", (released_at,),
    ).fetchone()
    if archived is None:
        return hold("No saved bag evidence is available from the release checkpoint.")
    release_bags = verified_bag_stock(
        json.loads(archived["payload"]), cfg["character"], released_at,
        maximum_age_seconds=max_age, required_after=claim["claimed_at"], cfg=cfg,
    )
    if release_bags["status"] != "VERIFIED":
        return hold("The saved bags at release cannot be verified.")
    decision = _Decision(db, cfg, now, "unknown", None)
    bags = decision._active_progress_bag()
    if bags["status"] != "VERIFIED":
        return hold("Current bags have no fresh verified capture.")
    if any(bags["quantities"].get(item, 0) != release_bags["quantities"].get(item, 0) for item in items):
        return hold("Claim output quantities differ from the release checkpoint.")
    for item in items:
        identity, later_rows = query_ledger_rows(
            db, cfg, account=decision.account, item=item, after_ts=released_at - 1, until_ts=now,
        )
        if not identity.valid or later_rows:
            return hold("Claim output has unreconciled or later ledger activity.")
        later_execution = db.execute(
            "SELECT 1 FROM executions WHERE item=? AND ts BETWEEN ? AND ? LIMIT 1",
            (item, released_at, now),
        ).fetchone()
        if later_execution:
            return hold("Claim output has a later execution record.")

    tickets, _, _ = decision._claim_report_context(claim["report_ts"])
    receipt["orders"] = [
        {"ticket_key": key, "item": persisted[key]["item"], **decision._claim_order_progress(
            claim, key, persisted[key]["item"], persisted[key], tickets.get(key), items, bags,
        )}
        for key in keys
    ]
    receipt["status"] = "verified" if all(
        order["progress"]["status"] == "verified" for order in receipt["orders"]
    ) else "unverified"
    return receipt
