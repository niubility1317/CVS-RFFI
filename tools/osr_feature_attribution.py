"""Attribution on frozen rows only. No query fitting, new decision thresholds or output labels."""
import csv
import sys
import numpy as np
from tools.osr_bottlenecks import geometry, within, SIZES, OLD
from experiments.osr.cycle_pair import cached_prefix
from experiments.osr.score import methods, ranking, verify_predictions, weights
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def attribution(config):
    cfg, _, root = runtime(config)
    assert read(root/'summary/status.json')['complete']
    ids, outputs = verify_predictions(root,cfg)
    truth = read(root.parent/cfg['reference_run']/'private/truth.json')
    labels = {r['id']: r['y'] for r in truth['queries']}
    assert len(ids)==len(labels)==1728 and set(ids)==set(labels)
    y = np.array([labels[i] for i in ids])
    q = cached_prefix(root.parent/cfg['mirror_ref']/'prediction-input','query',ids)
    ref = read(root/'summary/metrics.json')
    arms,primary = methods(cfg)
    j = arms.index(primary)
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(('path','n','method','known','unknown','auc','correct','winner_auc','within_hit',
                  'accepted_correct','within_accepted_hit','unknown_meaningful'))
    for path,offset in [('raw',0),('dura',21)]:
        for n in SIZES:
            pred, scores = outputs[path,n]
            live = scores[:,j]>=0
            known, unknown = y<n, y>=n
            k,u = weights(y,known),weights(y,unknown)
            with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as bank:
                assert bank['names'].tolist()==truth['roster'][:n]
                metrics = geometry(q,bank['support'],offset)
            with np.load(root.parent/cfg['classifier_ref']/path/f'pred-{n}.npz',allow_pickle=False) as head:
                assert np.array_equal(head['ids'],ids) and np.array_equal(pred,head['y'])
                scalar = head['raw_scores']
            for key,h in [*metrics.items(),('R17B_and_gate',scalar)]:
                if key=='R17B_and_gate':
                    hit = pred==y
                    score = scores[:,j]
                    expected = next(r for r in ref if r['n']==n and r['path']==path and
                                    r['arm']==primary and r['subset']=='all')
                else:
                    hit = h.argmax(1)==y
                    score = h.max(1)
                own = h[np.flatnonzero(known),y[known]]
                opponent = h[unknown].max(1)
                pos = within(h,y,n)==y
                valid = key!='R17B_and_gate' or n==OLD
                a = ranking(score,k,u,hit)['auc']
                if key=='R17B_and_gate':
                    np.testing.assert_allclose([a,k@hit,k@(live&hit)],
                                               [expected['auc'],expected['B'],expected['A']],atol=1e-10)
                win = np.mean((own[:,None]>opponent)+.5*(own[:,None]==opponent)) if valid else ''
                out.writerow((path,n,key,known.sum(),unknown.sum(),a,int((known&hit).sum()),win,
                              int((known&pos).sum()),int((known&live&hit).sum()),
                              int((known&live&pos).sum()),int(valid)))


if __name__=='__main__':
    attribution(sys.argv[1])
