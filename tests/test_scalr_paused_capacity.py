import json

from experiments.pamf_phase2_practical import scalr_shared_dispatch as dispatch


def test_paused_reservations_hold_capacity_until_owner_pid_has_exited(tmp_path,monkeypatch):
    proc = tmp_path/'proc'
    for pid,state in [(5,'Z'),(6,'R'),(7,'S')]:
        d = proc/str(pid)
        d.mkdir(parents=True)
        (d/'stat').write_text(f'{pid} (python process) {state} 1')
    shared = tmp_path/'queues'
    shared.mkdir()
    monkeypatch.setattr(dispatch,'PROC',proc,raising=False)
    monkeypatch.setattr(dispatch,'devices',lambda:({2:('card',11000)},{('card',6):2000}))
    queue = shared/'REC.json'
    rows = [dict(gpu=2,peak_mib=3000,pid=i) for i in [4,5,6,7]]
    queue.write_text(json.dumps(dict(paused=True,reservations=rows)))
    assert dispatch.capacity(shared,2,[])==7000
    queue.write_text(json.dumps(dict(paused=False,reservations=rows)))
    assert dispatch.capacity(shared,2,[])==1000
    queue.write_text(json.dumps(dict(paused=True,reservations=[dict(gpu=2,peak_mib=3000,pid=None)])))
    (shared/'OSR.json').write_text(json.dumps(dict(owner='OSR',ready=['opened'],peak_mib=6000)))
    assert dispatch.capacity(shared,2,[])==2000
