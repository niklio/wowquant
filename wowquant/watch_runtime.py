"""Refresh a read-only watcher in place after a verified runtime release."""

from hashlib import sha256
import json
import os
import sys


WATCH_RUNTIME_FILES = (
    "wowquant/watch_runtime.py", "wowquant/craft_watch.py", "wowquant/executor_decision.py",
    "wowquant/next_task.py", "wowquant/craft_execution.py", "wowquant/passive_posting.py",
    "wowquant/balance.py", "wowquant/store.py",
)


def source_generation(root):
    stats = ((root / name).stat() for name in WATCH_RUNTIME_FILES)
    return tuple((info.st_ino, info.st_size, info.st_mtime_ns) for info in stats)


def matching_release(root, backups):
    """Require a passing release receipt for these exact watcher sources."""
    actual = {name: sha256((root / name).read_bytes()).hexdigest() for name in WATCH_RUNTIME_FILES}
    releases = []
    for path in backups.iterdir():
        suffix = path.name.rsplit("-", 1)[-1]
        if suffix.isdecimal() and path.is_dir() and not path.is_symlink():
            releases.append((int(suffix), path))
    for _, directory in sorted(releases, reverse=True):
        manifest = directory / "verified-runtime.sha256"
        try:
            receipt = json.loads((directory / "release.json").read_text())
            passed = receipt.get("tests", {}).get("passed")
            if (receipt.get("status") not in ("released", "installed_pending_live_addon_load")
                    or type(passed) is not int or passed < 1
                    or receipt.get("runtime_manifest") != str(manifest.relative_to(root))):
                continue
            expected = {}
            for line in manifest.read_text().splitlines():
                digest, name = line.split(maxsplit=1)
                if name in expected:
                    raise ValueError("Duplicate runtime path in release manifest")
                expected[name] = digest
            if all(expected.get(name) == digest for name, digest in actual.items()):
                return directory.name
        except (OSError, AttributeError, ValueError):
            continue
    return None


def refresh_on_release(root, backups, argv, *, replace_process=os.execv):
    """Return a polling hook that preserves PID, argv, and output streams."""
    initial = source_generation(root)
    previous = initial
    command = [sys.executable, "-m", "wowquant", "craft-watch", *argv]

    def refresh():
        nonlocal initial, previous
        try:
            generation = source_generation(root)
            stable = generation == previous
            previous = generation
            if (generation != initial and stable and matching_release(root, backups)
                    and source_generation(root) == generation):
                replace_process(sys.executable, command)
                initial = generation
        except OSError:
            # Keep the current read-only watcher if a deployment is incomplete.
            return

    return refresh
