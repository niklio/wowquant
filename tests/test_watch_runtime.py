from hashlib import sha256
import json
import sys

from wowquant.watch_runtime import WATCH_RUNTIME_FILES, refresh_on_release


def test_watcher_refreshes_once_with_the_original_claim_and_deadline(tmp_path):
    (tmp_path / "wowquant").mkdir()
    for name in WATCH_RUNTIME_FILES:
        (tmp_path / name).write_text("original\n")
    backups = tmp_path / "source-backups"
    previous = backups / "watcher-100"
    previous.mkdir(parents=True)
    installs = []
    args = ["--claim-id", "claim", "--after", "100", "--deadline", "200"]
    refresh = refresh_on_release(tmp_path, backups, args, replace_process=lambda *call: installs.append(call))

    def commit(directory):
        manifest = directory / "verified-runtime.sha256"
        manifest.write_text("".join(
            f"{sha256((tmp_path / name).read_bytes()).hexdigest()}  {name}\n" for name in WATCH_RUNTIME_FILES
        ))
        (directory / "release.json").write_text(json.dumps({
            "status": "released", "tests": {"passed": 100}, "runtime_manifest": str(manifest.relative_to(tmp_path)),
        }))

    commit(previous)
    refresh()
    assert not installs
    (tmp_path / "wowquant/passive_posting.py").write_text("new code\n")
    refresh()
    refresh()
    assert not installs
    current = backups / "watcher-101"
    current.mkdir()
    commit(current)
    (tmp_path / "wowquant/next_task.py").write_text("changed after checksum\n")
    refresh()
    refresh()
    assert not installs
    commit(current)
    refresh()
    refresh()
    assert installs == [(sys.executable, [sys.executable, "-m", "wowquant", "craft-watch", *args])]
