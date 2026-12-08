import json
from wowquant import ui_exec


def test_send_chat_uses_slash_without_escape(monkeypatch):
    recorded = []
    monkeypatch.setattr(ui_exec, "_run_driver", lambda actions: (recorded.append(actions), {"ok": True})[1])
    res = ui_exec.send_chat("/wqscan 279981")
    assert res == {"ok": True}
    assert len(recorded) == 1
    actions = recorded[0]
    assert "escape" not in actions
    assert actions[:3] == ["click", "410", "85"]
    assert "key" in actions and "/" in actions
    assert "paste" in actions and "/wqscan 279981" in actions
    assert actions[-2:] == ["key", "return"]


def test_ui_scan_polls_without_blind_sleep(monkeypatch, capsys):
    chats = []
    wowq_calls = []
    monkeypatch.setattr(ui_exec, "send_chat", lambda cmd, unfocus=True: (chats.append((cmd, unfocus)), {"ok": True})[1])
    monkeypatch.setattr(ui_exec, "_latest_bag_checkpoint_ts", lambda: int(ui_exec.time.time()) - 2)
    monkeypatch.setattr(ui_exec.time, "sleep", lambda _: None)

    def fake_wowq(argv, timeout=45):
        wowq_calls.append(argv)
        return {"returncode": 0, "data": {"status": "ok", "next_step": {"action": "post"}}}

    monkeypatch.setattr(ui_exec, "_run_wowq", fake_wowq)
    rc = ui_exec.main(["scan", "--items", "279981", "--bags", "--owned"])
    assert rc == 0
    assert chats == [("/wqscan 279981", True), ("/run GetOwnerAuctionItems()", False)]
    assert len(wowq_calls) == 3
    assert "--live-scan-after" in wowq_calls[0]
    assert "--live-bags-after" in wowq_calls[1]
    assert "--live-owned-after" in wowq_calls[2]
    out = json.loads(capsys.readouterr().out)
    assert out["schema"] == "wowquant.ui_scan.v1"
    assert out["next_step"] == {"action": "post"}


def test_ui_post_commit_journals_checkpoints_and_releases(tmp_path, monkeypatch, capsys):
    journal = tmp_path / "journal.jsonl"
    monkeypatch.setattr(ui_exec, "JOURNAL_PATH", journal)
    driver_calls = []
    chats = []
    wowq_calls = []
    monkeypatch.setattr(ui_exec, "_run_driver", lambda actions: (driver_calls.append(actions), {"ok": True})[1])
    monkeypatch.setattr(ui_exec, "_wait_for_created_signal", lambda after, timeout_s: True)
    monkeypatch.setattr(ui_exec, "send_chat", lambda cmd, unfocus=True: (chats.append(cmd), {"ok": True})[1])

    def fake_wowq(argv, timeout=45):
        wowq_calls.append(argv)
        if argv[0] == "post-observe":
            return {"returncode": 0, "data": {
                "status": "listing_observed",
                "auction_id": 405999,
                "listed_at": 1796694000,
                "wallet_copper": 394613,
            }}
        if argv[0] == "collect":
            return {"returncode": 0, "data": {"status": "ok", "next_step": {"action": "wait"}}}
        if argv[0] == "craft-release":
            return {"returncode": 0, "data": {"status": "RELEASED", "next_step": {"action": "next"}}}
        raise AssertionError(argv)

    monkeypatch.setattr(ui_exec, "_run_wowq", fake_wowq)
    rc = ui_exec.main([
        "post-commit",
        "--claim-id", "c1", "--ticket", "craft:279981:1229737",
        "--item", "279981", "--name", "Basic Campfire Kit",
        "--quantity", "30", "--unit-price", "62", "--hours", "24",
        "--wallet-before", "394614", "--deposit-cap", "30",
        "--auto-release",
    ])
    assert rc == 0
    assert len(driver_calls) == 1
    assert chats == ["/wqcheckpoint ledger"]
    assert [c[0] for c in wowq_calls] == ["post-observe", "collect", "craft-release"]
    lines = [json.loads(l) for l in journal.read_text().splitlines()]
    assert len(lines) == 1
    assert lines[0]["auction_id"] == 405999
    assert lines[0]["deposit_copper"] == 1
    assert lines[0]["wallet_after"] == 394613
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "committed"
    assert out["next_step"] == {"action": "next"}


def test_ui_craft_starts_profession_and_recipe(monkeypatch, capsys):
    chats = []
    monkeypatch.setattr(ui_exec, "send_chat", lambda cmd, unfocus=True: (chats.append((cmd, unfocus)), {"ok": True})[1])
    monkeypatch.setattr(ui_exec.time, "sleep", lambda _: None)
    rc = ui_exec.main(["craft", "--profession", "Cooking", "--recipe", "1229737", "--count", "60"])
    assert rc == 0
    assert chats == [('/run CastSpellByName("Cooking")', True), ("/run C_TradeSkillUI.CraftRecipe(1229737, 60)", False)]
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["count"] == 60


def test_ui_go_auto_recovers_start_refusal_and_opens_target(monkeypatch, capsys):
    driver_calls = []
    monkeypatch.setattr(ui_exec, "_run_driver", lambda actions: (driver_calls.append(actions), {"ok": True})[1])
    runs = []

    class FakeProc:
        def __init__(self, rc, stdout):
            self.returncode = rc
            self.stdout = stdout
            self.stderr = ""

    def fake_run(argv, **kwargs):
        runs.append(argv)
        if len(runs) == 1:
            return FakeProc(2, json.dumps({
                "event": "station_route_error",
                "start_recovery": {"navigate_argv": ["./wowq", "navigate", "auction_house_route_start", "mailbox", "--cache", "/tmp/c.json"]},
            }) + "\n")
        return FakeProc(0, json.dumps({"event": "station_route_arrived", "from": "auction_house_route_start", "to": "mailbox"}) + "\n")

    monkeypatch.setattr(ui_exec.subprocess, "run", fake_run)
    rc = ui_exec.main(["go", "auction_house", "mailbox"])
    assert rc == 0
    assert len(runs) == 2
    assert runs[1][-2:] == ["--cache", "/tmp/c.json"]
    assert driver_calls[0][:3] == ["click", "1346", "55"]
    assert driver_calls[1][:3] == ["rclick", "805", "442"]
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is True and out["auto_recovered"] is True and out["opened_ui"] is True

