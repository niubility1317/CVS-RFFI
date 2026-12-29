from pathlib import Path
import json
import csv
import numpy as np
import pytest

from experiments.pamf_phase2_practical import scalr_cross_pool as run, scalr_transfer_score as score


def config():
    return json.loads((Path(__file__).parents[1]/'configs/pamf_phase2_scalr_cross_pool_20261230.json').read_text())


def test_independent_units_and_input_binding():
    cfg = config()
    run.check(cfg)
    assert len({run.leaf(Path('runs'),u) for u in cfg['units']})==10
    assert len({s for u in cfg['units'] for s in u['splits']})==40
    for delta in [dict(seed=2026092701),dict(alignment={}),dict(gate='open'),
                  dict(units=cfg['units'][:5]*2),dict(arms=['R42'])]:
        with pytest.raises(ValueError):
            run.check(dict(cfg,**delta))


def test_prefix_history_permutation_rejected(tmp_path):
    u = config()['units'][0]
    sid = u['splits'][1]
    for sub in ('splits','support_labels'):
        (tmp_path/sub).mkdir()
    ids = np.arange(80).astype(str)
    names = [str(i) for i in range(11)]
    s = dict(capsule_id=u['capsule_id'],split_id=sid,registered_classes=names,k=5,new_count=5,
             protocol_schema='p2_min_v1',phase2_data_status='VALIDATED_ONCE',support_indices=list(range(55)))
    (tmp_path/'splits'/(sid+'.json')).write_text(json.dumps(s))
    np.save(tmp_path/'ids.npy',ids)
    np.save(tmp_path/'received.npy',np.zeros((80,2,256),np.float32))
    np.save(tmp_path/'support_labels'/(sid+'.npy'),np.arange(55)//5)
    _,_,y,iq = run.support(tmp_path,u,sid,5,names[:6],ids[:30].tolist())
    assert y.size==25 and iq.shape==(25,2,256) and y[0]==6
    with pytest.raises(ValueError,match='history'):
        run.support(tmp_path,u,sid,5,names[:6],ids[:30][::-1].tolist())


def test_truth_last_and_independent_pool_scoring(tmp_path):
    inp,root = tmp_path/'episodes',tmp_path/'out'
    cfg = config()
    # Two distinct pools on the same receiver. Scores must remain separate.
    cfg.update(units=[cfg['units'][0],cfg['units'][5]], sessions=[0,5,10,20])
    rt = dict(data_root=str(inp))
    root.mkdir()
    (root/'predictions_complete.json').write_text(json.dumps(dict(status='OPEN',truth_read=False)))
    with pytest.raises(ValueError,match='Truth unavailable'):
        score.score(cfg,rt,root,fresh=True)
    for i,u in enumerate(cfg['units']):
        dest = run.leaf(root,u)
        dest.mkdir(parents=True)
        truth = inp/'score_only'/u['pool']/u['episode']
        truth.mkdir(parents=True)
        y = np.repeat(np.arange(26),2)
        np.savez(truth/(u['rx']+'.npz'),labels=y,days=np.arange(len(y))%2,scene_indices=np.arange(len(y))%2)
        rows = []
        for n in cfg['sessions']:
            keep = np.flatnonzero(y<n+6)
            known = y[keep]
            rows.append(dict(n=n))
            block = dict(ids=keep,names=np.arange(n+6),coherence=np.resize([.3,.7,.9,1.],len(keep)))
            for arm in cfg['arms']:
                pred = known.copy()
                if i and arm=='memory':
                    pred[0] = 1
                block[arm] = pred
                block['old_'+arm] = np.minimum(5,pred)
                if n:
                    block['new_'+arm] = np.maximum(6,pred)
            np.savez(dest/f'pred-{n}.npz',**block)
        (dest/'complete.json').write_text(json.dumps(dict(rows=rows,peak_mib=0,query_s=0)))
    (root/'predictions_complete.json').write_text(json.dumps(dict(status='ALL_PREDICTIONS_FIXED',truth_read=False)))
    score.score(cfg,rt,root,fresh=True)
    with (root/'results/units.csv').open(encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['arm']=='memory' and r['classes']=='26']
    assert [(r['pool'],r['correct']) for r in rows]==[('P02','52'),('P03','51')]
    with (root/'results/coherence.csv').open(encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f) if r['arm']=='memory' and r['group']=='all' and r['classes']=='26']
    assert sum(int(r['count']) for r in rows)==104
    assert sum(int(r['net']) for r in rows)==-1
