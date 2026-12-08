import zlib

from wowquant.quest_items import marker_items, protected_items, restedxp_items
from wowquant.store import connect


def test_quest_markers_require_a_quest_and_apply_to_character():
    guide = """
    step << Alliance Warrior
        .addquestitem 21001,101
        .collect 21002,2,102,1
        .collect 21003,1,102,0
        .collect 21004,1,103,1 << Mage
        .collect 21005,4
    step << Horde
        .addquestitem 21006,104
    """
    assert marker_items(guide, "alliance", "warrior") == {21001, 21002}


def test_authorized_saved_cache_and_metadata_both_protect_inventory(tmp_path):
    saved_path = tmp_path / "WTF/Account/account/SavedVariables/RXPGuides.lua"
    saved_path.parent.mkdir(parents=True)

    def guide_blob(guide):
        stream = zlib.compressobj(wbits=-zlib.MAX_WBITS)
        packed = stream.compress(guide.encode()) + stream.flush()
        return '"' + "".join(f"\\{byte:03d}" for byte in packed) + '"'

    saved_path.write_text(
        'RXPDB={profileKeys={["Steve - PvE"]="global"},profiles={global={guides={'
        '{enabledFor="Alliance Warrior",groupOrContent=' + guide_blob("step\n.addquestitem 21001,121") + '},'
        '{enabledFor="Horde",groupOrContent=' + guide_blob("step\n.addquestitem 21002,122") + '}'
        '}}}}'
    )
    cfg = {"wow_root": str(tmp_path), "account": "account", "character": "Steve-?",
           "character_class": "Warrior", "faction": "Alliance"}
    assert restedxp_items(cfg) == {21001}
    with connect(tmp_path / "research.sqlite3") as db:
        db.executemany(
            "INSERT INTO items VALUES (?,?,?,?,?,?,?,?)",
            [(21010, "Native quest", 1, 0, 12, 0, 1, 0),
             (21011, "Quest-bound", 1, 0, 0, 0, 1, 4),
             (21012, "Normal", 1, 0, 0, 0, 1, 0)],
        )
        assert protected_items(db, cfg) == {21001, 21010, 21011}
    cfg["restedxp_fallback_items"] = [21001]
    saved_path.write_text("RXPDB={")
    assert restedxp_items(cfg) == {21001}
