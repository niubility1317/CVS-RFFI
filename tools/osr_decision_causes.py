"""Partition a frozen dynamic decision into the actual global and entry events."""
import csv
import sys

import numpy as np

from experiments.osr import admission, transition
from experiments.osr.score import verify_predictions,methods
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def main(config):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='local_exposure' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    arms,_=methods(cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    lookup={r['id']:r for r in truth['queries']}
    assert len(ids)==len(lookup)==1728 and set(lookup)==set(ids)
    y=np.array([lookup[x]['y'] for x in ids])
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['path','n','arm','group','count','global_fail','no_new_win','odds_fail',
                  'kept','opened','always','accepted','rejected'])
    for path in cfg['paths']:
        for name in ('weighted_event','local_event'):
            j=arms.index(name)
            prev=None
            continuous=np.ones(len(ids),bool)
            start=0
            for n in cfg['stages']:
                pred,scores=outputs[path,n]
                with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
                    assert np.array_equal(ids,f['ids']) and f['arms'].tolist()==list(arms)
                    h=f['evidence'].reshape(len(ids),4,n)[:,j//2]
                with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
                    cut=f['cuts'][-1,j//2]
                glob=transition.pool(h)>=cut[1,0]
                live=scores[:,j]>=0
                if start:
                    tests,win,_=admission.values(h,h,start)
                    waiting=glob&~prev
                    miss=waiting&(win<0)
                    low=waiting&(win>=0)&(tests[:,1]<cut[2,1])&(cut[2,5]==0)
                    kept=glob&prev
                    opened=waiting&~miss&~low
                else:
                    kept=miss=low=np.zeros_like(live)
                    opened=glob
                np.testing.assert_array_equal(glob,scores[:,j-1]>=0)
                np.testing.assert_array_equal(live,kept|opened)
                np.testing.assert_array_equal(~live,~glob|miss|low)
                continuous&=live
                groups={'hit':y==pred,'miss':(y<n)&(y!=pred),
                        'old_hit':(y<6)&(y==pred),
                        'history_hit':(y>=6)&(y<start)&(y==pred),
                        'batch_hit':(y>=start)&(y<n)&(y==pred)&(start>0),
                        'future':(y>=n)&(y<26),'permanent':y>=26}
                assert np.all(pred<n) and np.all(pred>=0)
                for group,mask in groups.items():
                    counts=[int((mask&v).sum()) for v in (~glob,miss,low,kept,opened,continuous,live,~live)]
                    assert sum(counts[:5])==mask.sum()
                    out.writerow([path,n,name,group,int(mask.sum()),*counts])
                prev=live
                start=n


if __name__=='__main__':
    main(sys.argv[1])
