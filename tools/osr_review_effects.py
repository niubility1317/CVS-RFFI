"""Audit the frozen review and recovery interventions, without choosing a new cut."""
import csv
import sys
import numpy as np

from experiments.osr import admission
from experiments.osr.reciprocal_review import corroboration, ARMS
from experiments.osr.score import verify_predictions
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def main(config):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='reciprocal_review' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    lookup={r['id']:r for r in truth['queries']}
    assert len(ids)==len(lookup)==1728 and set(lookup)==set(ids)
    y,day=(np.array([lookup[i][k] for i in ids]) for k in ('y','day'))
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(('path','n','subset','group','count','base','recovery','review','both',
                  'base_always','both_always','gained','lost','passed_global','old_top','qualify',
                  'eligible','restored','renewed','base_restored','dropped_now','dropped_before',
                  'lower','upper','eligible_max','eligible_mean','eligible_odds','eligible_alignment'))
    for path in cfg['paths']:
        start=0
        past=None
        continuous=None
        for n in cfg['stages']:
            pred,scores=outputs[path,n]
            with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
                assert np.array_equal(ids,f['ids']) and f['arms'].tolist()==list(ARMS)
                h=f['evidence'].reshape(len(ids),4,n)[:,1]
            with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
                cut=f['cuts'][-1,3]
                low,high=f[f'limits_{n}']
                z=corroboration(h,f[f'ref_{n}'],f[f'shift_{n}'][1])
            odds=admission.log_odds(h,h.argmax(1))
            aligned=(z-odds)/np.sqrt(n-2)
            gate=scores[:,2]>=0
            arms=scores[:,[3,5,6,7]].T>=0
            base,recovery,review,both=arms
            if not start:
                top=qualify=eligible=restored=renewed=base_restored=np.zeros(len(ids),bool)
                dropped_now=base&~both
                np.testing.assert_array_equal(both,gate&(z>=low))
                continuous=arms.copy()
            else:
                tests,win,_=admission.values(h,h,start)
                opened=(win>=0)&((tests[:,1]>=cut[2,1])|(cut[2,5]==1))
                top=gate&(win<=0)
                qualify=top&(z>=high)
                eligible=top&~past[3]&~opened
                restored=eligible&qualify
                renewed=top&past[3]&(z>=low)
                base_restored=qualify&~past[1]&~opened
                dropped_now=base&~both&past[3]
                np.testing.assert_array_equal(both,gate&((past[3]&(z>=low))|opened|qualify))
                np.testing.assert_array_equal(recovery,gate&(past[1]|opened|qualify))
                continuous&=arms
            assert np.all(~review|both) and np.all(~both|recovery) and np.all(~review|base)
            assert np.all(~base|recovery)
            flags=[base,recovery,review,both,continuous[0],continuous[3],~base&both,base&~both,
                   gate,top,qualify,eligible,restored,renewed,base_restored,dropped_now,base&~both&~dropped_now]
            groups={'hit':y==pred,'miss':(y<n)&(y!=pred),'old_hit':(y<6)&(y==pred),
                    'history_hit':(y>=6)&(y<start)&(y==pred),'batch_hit':(y>=start)&(y==pred)&(start>0),
                    'future':(y>=n)&(y<26),'permanent':y>=26}
            for label,sub in [('all',np.ones(len(ids),bool))]+[(d,day==d) for d in np.unique(day)]:
                for role,mask in groups.items():
                    idx=mask&sub
                    counts=[int((idx&flag).sum()) for flag in flags]
                    candidate=idx&eligible
                    detail=[z[candidate].max(),z[candidate].mean(),odds[candidate].mean(),
                            aligned[candidate].mean()] if candidate.any() else ['']*4
                    out.writerow((path,n,label,role,idx.sum(),*counts,low,high,*detail))
            past=arms
            start=n


if __name__=='__main__':
    main(sys.argv[1])
