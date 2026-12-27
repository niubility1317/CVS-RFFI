"""Recover tie-corrected registration ranks from the already frozen additive evidence."""
import csv
import sys

import numpy as np
from experiments.osr.score import verify_predictions, methods
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def win(a,b):
    x = a[:,None]-b[None,:]
    return float(np.mean((x>0)+.5*(x==0)))


def main(config):
    cfg,_,root=runtime(config)
    assert read(root/'summary/status.json')['complete'] and cfg['verifier']=='orbit_kernel'
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    labels={r['id']:r['y'] for r in truth['queries']}
    assert len(ids)==len(labels)==1728 and set(labels)==set(ids)
    y=np.array([labels[i] for i in ids])
    arms,_ = methods(cfg)
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(('n','arm','role','tx','true_percentile','unknown_percentile',
                  'same_template_win','vs_full_max','highest_share','baseline_hit','updated_hit',
                  'lost_winner','new_winner','accepted_correct','unknown_winner','false_accept'))
    for i,n in enumerate(cfg['stages']):
        prev=cfg['stages'][i-1] if i else 6
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            assert np.array_equal(ids,f['ids']) and f['names'].tolist()==truth['roster'][:n]
            h=f['evidence'].reshape(len(ids),4,n)
        before=h[:,1].argmax(1)
        pred,scores=outputs['dura',n]
        u=y>=26
        for k in (2,3):
            # p=(wins+0.5)/(M+1) with midrank ties. Use the exact integer on the doubled grid.
            grid = 2*(1+np.where(np.arange(n)<6,25,30))
            a = np.exp(h[:,k]-h[:,1])*.5*grid
            np.testing.assert_allclose(a,np.rint(a),rtol=0,atol=1e-8)
            ranks=np.rint(a).astype(int)
            assert (ranks>=1).all() and (ranks<grid).all()
            common = ranks*(np.lcm.reduce(grid)//grid)
            chosen=common==common.max(1,keepdims=True)
            top=chosen/chosen.sum(1,keepdims=True)
            now=h[:,k].argmax(1)
            live=scores[:,2*k+1]>=0
            for j in range(n):
                keep=y==j
                extract=common[keep,j]
                out.writerow((n,arms[2*k+1],'old' if j<6 else 'history' if j<prev else 'batch',
                              truth['roster'][j],a[keep,j].mean()/grid[j],a[u,j].mean()/grid[j],
                              win(extract,common[u,j]),win(extract,common[u].max(1)),top[keep,j].mean(),
                              int((before[keep]==j).sum()),int((now[keep]==j).sum()),
                              int(((before[keep]==j)&(now[keep]!=j)).sum()),
                              int(((before[keep]!=j)&(now[keep]==j)).sum()),
                              int((live[keep]&(pred[keep]==j)).sum()),int((now[u]==j).sum()),
                              int((live[u]&(now[u]==j)).sum())))


if __name__=='__main__':
    main(sys.argv[1])
