"""Attribute conditional recovery to a fresh event or a carried decision."""
import csv
import sys

import numpy as np

from experiments.osr import admission
from experiments.osr.reciprocal_review import corroboration
from experiments.osr.conditional_recovery import ARMS
from experiments.osr.score import verify_predictions
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def main(config):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='conditional_recovery' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][key] for i in ids]) for key in ('y','day'))
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(('path','n','subset','group','count','base','current','wait','restored','fresh_gain',
                  'carried_gain','lost','always','initial','support_n','budget','fit_errors','upper',
                  'new_upper','low','first11','first16','first26','same_winner','high_old'))
    for path in cfg['paths']:
        start=0
        first=np.zeros(len(ids),int)
        for n in cfg['stages']:
            pred,s=outputs[path,n]
            with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
                assert np.array_equal(ids,f['ids']) and f['arms'].tolist()==list(ARMS)
                h=f['evidence'].reshape(len(ids),4,n)[:,1]
            with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
                cut=f['cuts'][-1,3]
                low,high=f[f'limits_{n}']
                new,total,allow,errors=f[f'wait_{n}']
                z=corroboration(h,f[f'ref_{n}'],f[f'shift_{n}'][1])
            gate,base,now=s[:,[2,5,7]].T>=0
            if start:
                tests,win,_=admission.values(h,h,start)
                entry=(win>=0)&((tests[:,1]>=cut[2,1])|(cut[2,5]==1))
                wait=gate&~prev&~entry&(win<=0)
                restored=wait&(z>=new)
                np.testing.assert_array_equal(now,gate&((prev&(z>=low))|entry|((win<=0)&(z>=new))))
                np.testing.assert_array_equal(base,gate&((control&(z>=low))|entry|((win<=0)&(z>=high))))
                first[(first==0)&restored]=n
                always&=now
            else:
                np.testing.assert_array_equal(now,base)
                wait=restored=np.zeros(len(ids),bool)
                initial=now.copy()
                always=initial.copy()
            gain=now&~base
            flags=[base,now,wait,restored,gain&restored,gain&~restored,base&~now,always,initial]
            where=[gain&(first==k) for k in (11,16,26)]
            assert np.array_equal(np.logical_or.reduce(where),gain)
            winner=h.argmax(1)
            groups={'hit':y==pred,'miss':(y<n)&(y!=pred),'old_hit':(y<6)&(y==pred),
                    'history_hit':(y>=6)&(y<start)&(y==pred),'batch_hit':(y>=start)&(y==pred)&(start>0),
                    'future':(y>=n)&(y<26),'permanent':y>=26}
            for name,sub in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                for role,g in groups.items():
                    mask=g&sub
                    count=lambda a:int((mask&a).sum())
                    out.writerow((path,n,name,role,mask.sum(),*map(count,flags),int(total),int(allow),
                                  int(errors),high,new,low,*map(count,where),count(restored&(winner==pred)),
                                  count(wait&(z>=high))))
            prev,control,start=now,base,n


if __name__=='__main__':
    main(sys.argv[1])
