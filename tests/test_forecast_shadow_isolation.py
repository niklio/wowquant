import ctypes
import io
import pickle

from wowquant import forecasts
from wowquant.forecast_service import _ShadowPickler
from wowquant.tape import Quote,Tape


def test_research_snapshot_skips_native_process_state():
    tape=Tape({1:{10:Quote(36000,25,30,100,30)}})
    tape._native_volume_windows={(1,0,1):ctypes.pointer(ctypes.c_int(3))}
    session=forecasts.Session(tape,{}, {},[],10,36000,operations={})
    session.native_replay=forecasts
    # Several fitted indexes can share the same tape and its quote history.
    session.spread_index={"tape":tape}
    state={"cash":1423,"holdings":[]}
    stream=io.BytesIO()
    _ShadowPickler(stream,protocol=pickle.HIGHEST_PROTOCOL).dump(
        [(36000,session,{},state)]
    )
    [(stamp,snapshot,_,recorded)]=pickle.loads(stream.getvalue())
    assert stamp==36000 and recorded==state
    assert snapshot.tape.get(1,10)==session.tape.get(1,10)
    assert snapshot.spread_index["tape"] is snapshot.tape
    assert snapshot.native_replay is None
    assert not hasattr(snapshot.tape,"_native_volume_windows")
    assert hasattr(tape,"_native_volume_windows")


def test_a_timed_out_comparison_gets_a_research_only_receipt(tmp_path,monkeypatch):
    import json
    import signal

    from wowquant import forecast_service

    monkeypatch.setattr(forecast_service,"SERVICE_DIR",tmp_path)
    monkeypatch.setattr(forecast_service.os,"waitpid",lambda pid,_: (pid,signal.SIGALRM))
    active={123:(2045,)}
    forecast_service._reap_shadows(active)
    assert not active
    result=json.loads((tmp_path/"shadows/2045.error.json").read_text())
    assert result=={"report_ts":2045,"research_only":True,"status":"timeout"}
