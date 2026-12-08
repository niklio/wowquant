"""Bounded local collector job. Reports update on new data, not every poll."""
import fcntl
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
logs=ROOT/'data/logs';logs.mkdir(parents=True,exist_ok=True)
with (ROOT/'data/tick.lock').open('a') as lock:
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:sys.exit(0)
    target=logs/'collector.log'
    if target.exists() and target.stat().st_size>2_000_000:
        target.replace(logs/'collector.previous.log')
    with target.open('a') as out:
        out.write(f'\n{time.strftime("%Y-%m-%d %H:%M:%S %Z")}\n');out.flush()
        env=os.environ.copy();env.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
        try:
            # A decision-triggered report can legitimately take several
            # minutes on the full integer frontier. Routine collection no
            # longer launches one, so this larger ceiling is exceptional
            # rather than extending every scheduled pass.
            entry = [str(ROOT/'.venv/bin/python'), '-m', 'wowquant', 'tick']
            with subprocess.Popen(entry, cwd=ROOT, stdout=out, stderr=out,
                                  env=env, start_new_session=True) as tick:
                try:
                    tick.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(tick.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    raise
            if tick.returncode:
                out.write(f'ERROR exit {tick.returncode}\n')
        except subprocess.TimeoutExpired:out.write('ERROR collector exceeded 600 seconds\n')
