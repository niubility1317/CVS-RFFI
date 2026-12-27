"""R70 support-only compatibility check. Never reads query files or truth-side tables."""
from pathlib import Path
import argparse
import csv
import numpy as np

from experiments.pamf_phase2_practical.scalr_registration import Registration
from experiments.pamf_phase2_practical.scalr_raw_handoff import candidates, PrototypeReadout
from tools.scalr_label_permutation import load_support


def records(root,rx):
    data,ids,fixed=load_support(root,rx)
    def take(i):
        return {k:v[i] for k,v in data.items()}
    prior=0
    for count in (6,11,16,26):
        cut=5*count
        labels=tuple(str(k) for k in range(prior//5,count))
        args=labels,take(slice(prior,cut)),np.arange(prior,cut)//5,ids[prior:cut]
        if prior==0:
            state=Registration.start(*args,path='S0Q0',version=str(count),fixed=fixed,readout='rephase')
        else:
            state=state.append(*args,version=str(count))
        head=PrototypeReadout.fit(state)
        changed=0
        errors=[]
        residual=[]
        # Each observation is passed through the single-input handoff independently.
        for i in (0,prior,cut-1) if prior else (0,cut-1):
            sample=take([i])
            ref=candidates(state,sample)
            out=candidates(state,sample,prototypes=head)
            changed+=ref['winner']!=out['winner']
            for k in ref:
                np.testing.assert_equal(out[k],ref[k])
            d=out['prototype_distances']
            assert len(d)==count and np.isfinite(d).all() and out['winner']!=out['prototype_rival']
            errors.append(abs(out['scores']-ref['scores']).max())
            residual.append(abs(d**2-out['whitened_distances']**2-out['embedding_distances']**2).max())
        yield dict(receiver=rx,classes=count,checks=len(errors),changed=changed,score_max_abs=max(errors),
                   distance_identity_max_abs=max(residual))
        prior=cut


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    rows=[r for rx in ('1-1','14-7') for r in records(args.root,rx)]
    with args.output.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
