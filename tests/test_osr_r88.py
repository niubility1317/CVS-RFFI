"""Protocol and truth-last checks for the one-path R88 handoff."""
from pathlib import Path

import numpy as np
import pytest

from experiments.osr.device_predictive import ARMS, SPACE
from experiments.osr.join_outputs import join_r88
from experiments.osr.score import score
from experiments.pamf_phase2_practical.io import read, write


def test_practical_r88_never_reorders_packets_or_consumes_a_gate(tmp_path):
    names = np.array(list('abcdef'))
    ids = np.arange(7).astype(str)
    y = np.arange(7) % 6
    g = dict(names=names,ids=ids,arms=ARMS,split='abc',space=SPACE,score=np.ones((7,len(ARMS))),
             evidence=np.ones((7,24)))
    f = dict(names=names,ids=ids,arm='neighbor',split='abc',y=y)
    for bad in (dict(ids=ids[::-1]),dict(names=names[::-1]),dict(arm='neighbor_free'),
                dict(y=y+1),dict(y=y.astype(float)),dict(score=g['score']),dict(split='clean')):
        with pytest.raises(ValueError):
            join_r88(g,dict(f,**bad),'abc',ARMS)
    cfg = read(Path(__file__).resolve().parents[1]/'configs/osr_device_predictive.json')
    cfg.update(stages=[6],splits=['abc'])
    runs = tmp_path/'runs'
    root = runs/cfg['run_id']
    data = runs/cfg['reference_run']
    done = dict(parent=cfg['parent'],model_seed=cfg['seed'],truth_read=False,query_fit=False,
                records=[dict(split='abc')])
    write(root/'osr/complete.json',dict(done,path='osr',module=SPACE))
    np.savez(root/'osr/pred-6.npz',**g)
    roster = [*names,'unknown']
    write(data/'private/truth.json',dict(roster=roster,near={'6':[6]},queries=[
        dict(id=uid,y=i,day='a',scene='practical_high') for i,uid in enumerate(ids)]))
    write(data/'built.json',dict(support=30,query=7))
    head = runs/cfg['classifier_ref']/'practical'
    write(head/'complete.json',dict(done,path='practical',module='R88/neighbor',input_path='S0Q0',
          release=str(tmp_path/'releases'/(cfg['r88_run']+'-release'))))
    np.savez(head/'pred-6.npz',**f)
    score(root,cfg)
    rows = read(root/'summary/metrics.json')
    assert {row['path'] for row in rows}=={'practical'}
    assert rows[0]['B']==pytest.approx(1.) and rows[0]['R']==0.
    assert read(root/'summary/status.json')['P0_development'] is False
