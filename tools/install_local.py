"""Install local read-only addons and the collector. Never starts WoW."""
import argparse
import hashlib
import json
import os
import plistlib
import shutil
import stat
import subprocess
import tempfile
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
LOCOMOTION_PROBE = ROOT / "native/vox_locomotion/Tools/EnvironmentPixelProbe.lua"
LOCOMOTION_SIDECAR = "WQNavigationTelemetry.lua"
LOCOMOTION_STARTUP = b"""local ready = CreateFrame("Frame")
ready:RegisterEvent("PLAYER_ENTERING_WORLD")
ready:SetScript("OnEvent", function(self)
    self:UnregisterEvent("PLAYER_ENTERING_WORLD")
    C_Timer.After(0, function()
"""


def _atomic_write(path: Path, data: bytes, mode: int) -> None:
    handle = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    staging = Path(handle.name)
    try:
        with handle:
            handle.write(data)
            handle.flush()
            os.fchmod(handle.fileno(), mode)
            os.fsync(handle.fileno())
        staging.replace(path)
    finally:
        staging.unlink(missing_ok=True)


def install_locomotion_telemetry(wow_root: Path) -> Path:
    """Load the checksum-bound Q20 side strip on each Forever UI start."""
    addon = wow_root / "Interface/AddOns/VoxAzerothTelemetry"
    toc = addon / "VoxAzerothTelemetry.toc"
    core = addon / "VoxAzerothTelemetry.lua"
    script = addon / LOCOMOTION_SIDECAR
    if any(path.is_symlink() or not path.is_file() for path in (toc, core)):
        raise ValueError("Expected the existing VoxAzerothTelemetry add-on.")
    manifest = toc.read_bytes()
    lines = [line.strip() for line in manifest.splitlines()]
    core_lines = core.read_bytes().splitlines()
    core_name = core.name.encode("ascii")
    script_name = script.name.encode("ascii")
    if (
        b"## Interface: 16001" not in lines
        or lines.count(core_name) != 1
        or b"local PROTOCOL_MAJOR = 9" not in core_lines
        or b"local CELL_COUNT = 19" not in core_lines
    ):
        raise ValueError("Locomotion telemetry requires the Forever Vox v9 add-on.")
    if b"WQRouteTestProbe.lua" in lines:
        raise ValueError("Remove the temporary Q20 probe before installing the sidecar.")
    if lines.count(script_name) > 1 or (
        script_name in lines and lines.index(script_name) < lines.index(core_name)
    ):
        raise ValueError("The sidecar must be loaded once, after VoxAzerothTelemetry.lua.")
    contents = LOCOMOTION_STARTUP + LOCOMOTION_PROBE.read_bytes() + b"\n    end)\nend)\n"
    if script.is_symlink() or (
        script.exists() and (not script.is_file() or script.read_bytes() != contents)
    ):
        raise ValueError(f"Refusing to replace a different sidecar: {script}")

    # The TOC is the activation point. A failed TOC write leaves the inert
    # sidecar in place and a retry can safely finish the installation.
    if not script.exists():
        _atomic_write(script, contents, 0o644)
    if script_name not in lines:
        newline = b"\r\n" if b"\r\n" in manifest else b"\n"
        if not manifest.endswith(b"\n"):
            manifest += newline
        manifest += script_name + newline
        _atomic_write(toc, manifest, stat.S_IMODE(toc.stat().st_mode))
    return script


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--addon',action='store_true')
    p.add_argument('--collector',action='store_true')
    p.add_argument(
        '--locomotion-telemetry',
        action='store_true',
        help='Add persistent read-only Q20 telemetry to the existing Forever Vox add-on',
    )
    args=p.parse_args()
    cfg=json.loads((ROOT/'config.json').read_text())
    if args.locomotion_telemetry:
        try:
            path=install_locomotion_telemetry(Path(cfg['wow_root']))
        except (OSError, ValueError) as exc:
            p.error(str(exc))
        print(f'Locomotion telemetry installed: {path}')
        print('Use /reload to load it. If the client cached the old add-on manifest, restart WoW once.')
    if args.addon:
        source=ROOT/'addon/WowQuantCapture'
        dest=Path(cfg['wow_root'])/'Interface/AddOns/WowQuantCapture'
        if dest.exists():
            backup=ROOT/'data/backups'/f'WowQuantCapture-{int(time.time())}'
            backup.parent.mkdir(parents=True,exist_ok=True)
            shutil.copytree(dest,backup)
        dest.mkdir(parents=True,exist_ok=True)
        for path in source.iterdir():
            if path.is_file():
                shutil.copy2(path,dest/path.name)
                assert hashlib.sha256(path.read_bytes()).digest()==hashlib.sha256((dest/path.name).read_bytes()).digest()
        print(f'Passive addon installed and byte-verified: {dest}')
        print('Restart WoW once and enable WoW Quant Capture. No game process was modified.')
    if args.collector:
        label='local.wowquant.collect'
        logs=ROOT/'data/logs';logs.mkdir(parents=True,exist_ok=True)
        plist=Path.home()/'Library/LaunchAgents'/f'{label}.plist'
        plist.parent.mkdir(parents=True,exist_ok=True)
        spec={'Label':label,'ProgramArguments':[str(ROOT/'.venv/bin/python'),str(ROOT/'tools/tick.py')],
              'WorkingDirectory':str(ROOT),'StartInterval':300,'RunAtLoad':True,
              'ProcessType':'Background','LowPriorityIO':True,'Nice':10,
              'StandardOutPath':str(logs/'launchd.out.log'),'StandardErrorPath':str(logs/'launchd.err.log')}
        service=f'gui/{os.getuid()}/{label}'
        exists=subprocess.run(['launchctl','print',service],capture_output=True).returncode==0
        if exists:subprocess.run(['launchctl','bootout',service],check=True)
        plist.write_bytes(plistlib.dumps(spec))
        subprocess.run(['plutil','-lint',str(plist)],check=True)
        subprocess.run(['launchctl','bootstrap',f'gui/{os.getuid()}',str(plist)],check=True)
        print(f'Collector scheduled every 5 minutes: {service}')
        print(f'Stop: launchctl bootout {service}')

if __name__=='__main__':main()
