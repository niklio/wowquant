"""Validate complete, same-observation inbox and wallet packets."""

from .live_quote import MAX_PACKET_BYTES, array, parse_integers


def decode_mail_checkpoint(packet, *, character, realm, house, now, maximum_age):
    if not 0 < len(packet) <= MAX_PACKET_BYTES:
        raise ValueError("Invalid mailbox packet size")
    identity, totals, rows, *returns = packet.decode("utf-8").split("\n")
    if len(returns) > 1:
        raise ValueError("Unexpected inbox checkpoint fields")
    version, sender, observed_realm, market, kind, stamp, header = identity.split("|")
    market, stamp = parse_integers(f"{market},{stamp}")
    if ((version, kind, sender, observed_realm, market) != ("WQ1", "mail_checkpoint_v1", character, realm, house)
            or not 0 < stamp <= now or now - stamp > maximum_age):
        raise ValueError("Unknown, stale, or mismatched mailbox observation")
    loaded, money, ah_money, wallet_cash, wallet_revision = parse_integers(header)
    if loaded > 500 or ah_money > money or (not loaded and money):
        raise ValueError("Invalid inbox count or proceeds")
    counts = {}
    for pair in totals.split(";") if totals else ():
        item, quantity = parse_integers(pair)
        if not item or not quantity or not loaded or item in counts:
            raise ValueError("Invalid or repeated inbox item")
        counts[item] = quantity
    seen, classified = set(), {}

    def attachment_layout(encoded):
        letters = {}
        for row in encoded.split(";") if encoded else ():
            index, slot, item, quantity = parse_integers(row)
            if not 1 <= index <= loaded or not 1 <= slot <= 16 or not item or not quantity or (index, slot) in seen:
                raise ValueError("Invalid or repeated inbox attachment")
            seen.add((index, slot))
            classified[item] = classified.get(item, 0) + quantity
            if classified[item] > counts.get(item, 0):
                raise ValueError("Classified attachments exceed the observed inbox total")
            letters.setdefault(index, []).append({"slot": slot, "item": item, "quantity": quantity})
        return [{"index": index, "attachments": attachments} for index, attachments in letters.items()]

    buyer_letters = attachment_layout(rows)
    return_letters = attachment_layout(returns[0]) if returns else []
    snapshot = {"at": stamp, "character": character, "realm": realm, "house": house, "complete": True,
                "loaded": loaded, "total": loaded, "money": money, "ahMoney": ah_money,
                "wallet_cash": wallet_cash, "wallet_revision": wallet_revision,
                "buyerLetters": buyer_letters, "returnLetters": return_letters}
    return snapshot, counts


def import_mail_checkpoint(db, cfg, snapshot, counts, observed_at):
    """Project a verified inbox into the account and capture tables together."""
    from .store import record_live_personal, saved

    with db:
        db.execute("BEGIN IMMEDIATE")
        account, capture = saved(db), saved(db, "capture")
        outcome = project_mail_checkpoint(cfg, account, capture, snapshot, counts, observed_at)
        if outcome == "ingested":
            record_live_personal(db, "account", account, observed_at)
            record_live_personal(db, "capture", capture, observed_at)
        return outcome


def project_mail_checkpoint(cfg, account, capture, snapshot, counts, observed_at):
    from .character_identity import resolve_inventory_entry

    character, _, realm = cfg["character"].partition("-")
    stamp = snapshot["at"]
    if ((snapshot.get("character"), snapshot.get("realm"), snapshot.get("house"), snapshot.get("complete"))
            != (character, realm, cfg["house"], True)
            or not 0 < stamp <= observed_at):
        raise ValueError("Mailbox checkpoint scope differs from the configured account")
    key, entry = resolve_inventory_entry(account, cfg, observed_at, place="mail")
    if entry is None or key not in (account.get("inventory") or {}):
        raise ValueError("No existing inventory is bound to the live mailbox")
    previous_mail = (capture.get("mailboxes") or {}).get(character) or {}
    previous_at = previous_mail.get("at") or 0
    existing_mail_at = (entry.get("at") or {}).get("mail") or 0
    if max(previous_at, existing_mail_at) > stamp:
        return "obsolete"
    wallets = capture.setdefault("wallets", {})
    current_wallet = wallets.get(character) or {}
    cash, revision = snapshot["wallet_cash"], snapshot["wallet_revision"]
    if current_wallet.get("revision") == revision and current_wallet.get("amount") != cash:
        raise ValueError("Mailbox and saved wallet disagree within one revision")
    if previous_at == stamp:
        comparable_fields = set(snapshot) - {"buyerLetters", "returnLetters"}
        for name in ("buyerLetters", "returnLetters"):
            old_layout = [{**letter, "attachments": array(letter.get("attachments") or [])}
                          for letter in array(previous_mail.get(name) or [])]
            if old_layout != snapshot.get(name, []):
                raise ValueError("Conflicting mailbox layouts share this timestamp")
        if any(previous_mail.get(field) != snapshot[field] for field in comparable_fields):
            raise ValueError("Conflicting mailbox observations share this timestamp")
    new_mail = {str(item): quantity for item, quantity in counts.items()}
    places = entry.setdefault("places", {})
    if existing_mail_at == stamp and places.get("mail", {}) != new_mail:
        raise ValueError("Inbox and inventory disagree within one observation")
    if previous_at == stamp and existing_mail_at == stamp:
        return "duplicate"
    if stamp >= (current_wallet.get("at") or 0):
        if revision < (current_wallet.get("revision") or 0):
            raise ValueError("Mailbox wallet revision predates the current wallet")
        wallets[character] = {"at": stamp, "character": character, "realm": realm, "house": cfg["house"],
                              "amount": cash, "revision": revision}
    capture.setdefault("mailboxes", {})[character] = snapshot
    capture["liveMailCheckpointAt"] = observed_at
    entry.setdefault("at", {})["mail"] = stamp
    places["mail"] = new_mail
    account["liveMailCheckpointAt"] = observed_at
    return "ingested"


def await_mail_checkpoint(cfg, after, wait_seconds=12):
    """Wait for a complete inbox observation at or after the requested checkpoint."""
    import json
    from pathlib import Path
    import time

    from .craft_execution import DEFAULT_PASSIVE_CHARACTER_STATE

    path = cfg.get("passive_character_state_path", DEFAULT_PASSIVE_CHARACTER_STATE)
    if not path:
        return None
    character, _, realm = cfg["character"].partition("-")
    maximum_age = int(cfg.get("max_balance_age_hours", 2) * 3600)
    deadline = time.monotonic() + wait_seconds
    while True:
        try:
            wire = json.loads(Path(path).read_bytes()).get("mail_checkpoint_v1")
            if type(wire) is str:
                mailbox, counts = decode_mail_checkpoint(wire.encode(), character=character, realm=realm,
                                                         house=cfg["house"], now=int(time.time()), maximum_age=maximum_age)
                if mailbox["at"] >= after:
                    return mailbox, counts
        except (OSError, UnicodeError, ValueError, TypeError, AttributeError):
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return None
        time.sleep(min(0.2, remaining))


def preserve_live_account_mail(disk, current, cfg):
    """Keep an already imported inbox across scheduled reads of older SavedVariables."""
    from .character_identity import resolve_inventory_entry

    stamp = current.get("liveMailCheckpointAt")
    if type(stamp) is not int:
        return disk
    key, entry = resolve_inventory_entry(current, cfg, place="mail")
    disk_key, disk_entry = resolve_inventory_entry(disk, cfg, place="mail")
    if entry is None or disk_entry is None or key != disk_key:
        return disk
    live_mail_at = (entry.get("at") or {}).get("mail", 0)
    disk_mail_at = (disk_entry.get("at") or {}).get("mail", 0)
    if type(live_mail_at) is not int or live_mail_at <= disk_mail_at:
        return disk
    disk_entry.setdefault("at", {})["mail"] = live_mail_at
    disk_entry.setdefault("places", {})["mail"] = (entry.get("places") or {}).get("mail", {})
    disk["liveMailCheckpointAt"] = stamp
    return disk


def preserve_live_capture_mail(disk, current, cfg):
    stamp = current.get("liveMailCheckpointAt")
    if type(stamp) is not int:
        return disk
    character, _, realm = cfg["character"].partition("-")
    source = (current.get("mailboxes") or {}).get(character) or {}
    target = (disk.get("mailboxes") or {}).get(character) or {}
    if ((source.get("character"), source.get("realm"), source.get("house"), source.get("complete"))
            != (character, realm, cfg["house"], True) or source.get("at", 0) <= target.get("at", 0)):
        return disk
    disk.setdefault("mailboxes", {})[character] = source
    wallet = (current.get("wallets") or {}).get(character) or {}
    old_wallet = (disk.get("wallets") or {}).get(character) or {}
    if (wallet.get("at", 0) > old_wallet.get("at", 0)
            and wallet.get("revision", 0) >= old_wallet.get("revision", 0)):
        disk.setdefault("wallets", {})[character] = wallet
    disk["liveMailCheckpointAt"] = stamp
    return disk
