"""Test template-specific exposure transfer on a completed, frozen open-set run."""
import csv
import sys

import numpy as np
from experiments.osr.score import verify_predictions, methods
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def main(config):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='template_exposure' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    arms,_=methods(cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    rows={z['id']:z for z in truth['queries']}
    assert len(rows)==len(ids)==1728 and set(ids)==set(rows)
    y,day=(np.array([rows[i][k] for i in ids]) for k in ('y','day'))
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(('n','date','arm','template','role','risk','shift','base_win','base_false',
                     'new_win','new_false','base_correct','new_correct','pseudo_budget','pseudo_open'))
    for i,n in enumerate(cfg['stages']):
        last=6 if not i else cfg['stages'][i-1]
        with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
            assert f['names'].tolist()==truth['roster'][:n] and f['counts'].tolist()==cfg['stages'][:i+1]
            delta=f[f'shift_{n}']
            audit=f['audit'][-1]
            assert np.all(audit[:,3]<=audit[:,2])
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            assert np.array_equal(f['ids'],ids)
            h=f['evidence'].reshape(len(ids),4,n)
        pred,score=outputs['dura',n]
        before=h[:,1].argmax(1)
        for j in range(2):
            np.testing.assert_allclose(h[:,j+2],h[:,1]+delta[j],atol=1e-10)
            after=h[:,j+2].argmax(1)
            slot=5+2*j
            for t in np.unique(day):
                unknown=(day==t)&(y>=26)
                assert unknown.sum()==240
                for k in range(n):
                    hit=(pred==y)&(y==k)&(day==t)
                    old=unknown & (before==k)
                    new=unknown & (after==k)
                    count=lambda a:int(a.sum())
                    writer.writerow((n,t,arms[slot],truth['roster'][k],
                        'old' if k<6 else 'history' if k<last else 'batch',
                        np.exp(-delta[j,k]),delta[j,k],count(old),count(old&(score[:,3]>=0)),
                        count(new),count(new&(score[:,slot]>=0)),count(hit&(score[:,3]>=0)),
                        count(hit&(score[:,slot]>=0)),*audit[2+j,2:4]))


if __name__=='__main__':
    main(sys.argv[1])
