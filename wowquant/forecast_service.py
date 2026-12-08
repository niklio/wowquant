"""Local report process that can reuse a validated market generation."""

from contextlib import closing
from copyreg import __newobj__
import fcntl
import json
from multiprocessing import AuthenticationError
from multiprocessing.connection import Client, Listener
import os
import pickle
from pathlib import Path
import secrets
import signal
import stat
import subprocess
import sys
import tempfile
import time

from .store import ROOT, config, connect

SERVICE_DIR=ROOT/"data"/"forecast-service"
START_SECONDS=4
REQUEST_SECONDS=120
SHADOW_TIMEOUT_SECONDS=75
MAX_SHADOW_CHILDREN=4


def _paths():
    SERVICE_DIR.mkdir(mode=0o700,parents=True,exist_ok=True)
    metadata=SERVICE_DIR.lstat()
    if (not stat.S_ISDIR(metadata.st_mode) or metadata.st_uid!=os.getuid()
            or metadata.st_mode&0o077):
        raise PermissionError("Forecast service directory must be private to its owner.")
    return SERVICE_DIR/"report.sock",SERVICE_DIR/"auth.key",SERVICE_DIR/"server.lock"


def _launch():
    from .executor_report import REPORT_LOCK_FD

    with (SERVICE_DIR/"service.log").open("a") as output:
        subprocess.Popen(
            [sys.executable,"-m","wowquant.forecast_service"],cwd=ROOT,
            stdin=subprocess.DEVNULL,stdout=output,stderr=output,start_new_session=True,
            env={key:value for key,value in os.environ.items() if key!=REPORT_LOCK_FD},
        )


def resident_report():
    """Get a completed report from the local process, or let the caller build it."""
    socket,key_path,_=_paths()
    deadline=time.monotonic()+START_SECONDS
    launched=False
    while True:
        try:
            with Client(str(socket),family="AF_UNIX",authkey=key_path.read_bytes()) as client:
                client.send({"request":"forecast"})
                if not client.poll(REQUEST_SECONDS):
                    return None
                result=client.recv()
                return result.get("report") if isinstance(result,dict) else None
        except (OSError,EOFError):
            if not launched:
                _launch()
                launched=True
            if time.monotonic()>=deadline:
                return None
            time.sleep(.075)


def _shadow_output(stamp,session,cfg,state):
    from .live import shadow_portfolios
    from .report import publish

    report={
        "report_ts":stamp,"market_fit_origin_at":session.decision_time,
        "research_only":True,"shadow":shadow_portfolios(session,cfg,diagnostic_state=state),
    }
    directory=SERVICE_DIR/"shadows"
    directory.mkdir(mode=0o700,exist_ok=True)
    publish(directory/f"{stamp}.json",json.dumps(report,allow_nan=False,separators=(",",":"))+"\n")


class _ShadowPickler(pickle.Pickler):
    def __init__(self,stream,protocol):
        from .forecasts import Session
        from .tape import Tape

        super().__init__(stream,protocol=protocol)
        self.session_type=Session
        self.tape_type=Tape

    def reducer_override(self,value):
        if isinstance(value,self.session_type):
            state=dict(vars(value),native_replay=None)
        elif isinstance(value,self.tape_type):
            state={name:item for name,item in vars(value).items()
                   if not name.startswith("_native_")}
        else:
            return NotImplemented
        return (__newobj__,(type(value),),state)


def _shadow_error(stamps,reason):
    from .report import publish

    directory=SERVICE_DIR/"shadows"
    directory.mkdir(mode=0o700,exist_ok=True)
    for stamp in stamps:
        if (directory/f"{stamp}.json").exists():
            continue
        failure={"report_ts":stamp,"research_only":True,"status":reason}
        publish(directory/f"{stamp}.error.json",json.dumps(failure)+"\n")


def _shadow_child(queued):
    # HiGHS has a process-wide native scheduler. The forked snapshot can
    # serialize data, while a fresh interpreter owns every numerical solve.
    signal.signal(signal.SIGALRM,signal.SIG_DFL)
    signal.alarm(SHADOW_TIMEOUT_SECONDS)
    os.nice(8)
    with tempfile.TemporaryFile(mode="w+b",dir=SERVICE_DIR) as snapshot:
        _ShadowPickler(snapshot,protocol=pickle.HIGHEST_PROTOCOL).dump(queued)
        snapshot.flush()
        snapshot.seek(0)
        os.set_inheritable(snapshot.fileno(),True)
        os.execv(sys.executable,[sys.executable,"-m","wowquant.forecast_service",
                                "--shadow-fd",str(snapshot.fileno())])


def _solve_shadows(fd):
    signal.signal(signal.SIGALRM,signal.SIG_DFL)
    signal.alarm(SHADOW_TIMEOUT_SECONDS)
    os.set_inheritable(fd,False)
    with (SERVICE_DIR/"shadow-solve.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with os.fdopen(fd,"rb") as stream:
            queued=pickle.load(stream)
        for args in queued:
            _shadow_output(*args)


def _reap_shadows(children):
    for pid,stamps in tuple(children.items()):
        finished,status=os.waitpid(pid,os.WNOHANG)
        if not finished:
            continue
        del children[pid]
        if os.WIFSIGNALED(status):
            reason=("timeout" if os.WTERMSIG(status)==signal.SIGALRM else "terminated")
            _shadow_error(stamps,reason)
        elif not os.WIFEXITED(status) or os.WEXITSTATUS(status):
            _shadow_error(stamps,"worker_failed")


def serve():
    from .model import research
    from .prepared_market import PreparedMarket

    socket,key_path,lock_path=_paths()
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        key_path.unlink(missing_ok=True)
        fd=os.open(key_path,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,"wb") as stream:
            key=secrets.token_bytes(32)
            stream.write(key)
        socket.unlink(missing_ok=True)
        (SERVICE_DIR/"server.pid").write_text(str(os.getpid())+"\n")
        prepared=PreparedMarket()
        with Listener(str(socket),family="AF_UNIX",authkey=key) as listener:
            children={}
            while True:
                _reap_shadows(children)
                queued=[]
                try:
                    connection=listener.accept()
                except AuthenticationError:
                    continue
                with connection as client:
                    try:
                        request=client.recv()
                        if request!={"request":"forecast"}:
                            raise ValueError("Unsupported forecast service request.")
                        cfg=config()
                        with closing(connect()) as db:
                            report=research(
                                db,cfg,forecast_workers=cfg.get("live_forecast_workers",1),
                                prepared=prepared,defer_shadow=lambda *args:queued.append(args),
                            )
                        try:
                            client.send({"report":report})
                        except (OSError,EOFError) as send_exc:
                            queued.clear()
                            print(f"Forecast service client disconnected during send: {send_exc}",flush=True)
                    except Exception as exc:
                        queued.clear()
                        prepared=PreparedMarket()
                        print(f"Forecast service request failed: {exc}",flush=True)
                        try:
                            client.send({"error":str(exc)})
                        except (OSError,EOFError):
                            pass
                if not queued:
                    continue
                _reap_shadows(children)
                stamps=tuple(args[0] for args in queued)
                if len(children)>=MAX_SHADOW_CHILDREN:
                    _shadow_error(stamps,"queue_full")
                    continue
                try:
                    child=os.fork()
                except OSError as exc:
                    _shadow_error(stamps,"launch_failed")
                    print(f"Forecast comparison launch failed: {exc}",flush=True)
                    continue
                if child:
                    children[child]=stamps
                    continue
                lock.close()
                try:
                    _shadow_child(queued)
                except BaseException as exc:
                    print(f"Forecast comparison snapshot failed: {exc}",flush=True)
                finally:
                    os._exit(1)


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--shadow-fd":
        _solve_shadows(int(sys.argv[2]))
    else:
        serve()
