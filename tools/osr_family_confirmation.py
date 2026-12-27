"""Compare frozen cross-family choices against exact within-device/date mismatching."""
import csv
import sys

import numpy as np
from scipy.special import softmax
from experiments.osr import family_agreement as g
from experiments.osr.cycle_pair import cached_prefix
from experiments.osr.score import verify_predictions
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def off_diagonal(p,q):
    """Mean of <p_i, q_j> over distinct records, without sampling."""
    return ((p.sum(0)*q.sum(0)).sum()-(p*q).sum())/(len(p)*(len(p)-1))


def analyze(config):
    cfg, _, root = runtime(config)
    assert cfg['verifier']=='family_agreement' and read(root/'summary/status.json')['complete']
    ids, outputs = verify_predictions(root,cfg)
    truth = read(root.parent/cfg['reference_run']/'private/truth.json')
    records = {r['id']:r for r in truth['queries']}
    assert set(ids)==set(records) and len(ids)==1728
    y,date = (np.array([records[i][field] for i in ids]) for field in ('y','day'))
    q = cached_prefix(root.parent/cfg['mirror_ref']/'prediction-input','query',ids)
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(('n','device','day','role','count','neural_hit','radio_hit','joint_hit',
                     'agree','agree_hit','expected_agree','mean_factor','expected_factor',
                     'accepted','accepted_agree','correct','baseline','peak','neural_top','radio_top'))
    for n in cfg['stages']:
        gate=g.Membership.load(root/'osr'/f'state-{n}.npz').gate
        ref,score=outputs['dura',n]
        chunks=[g.observe(q[j:j+128],gate.x,gate.params['table'],gate.means) for j in range(0,len(q),128)]
        h,base,left,right=np.concatenate(chunks,axis=1)
        np.testing.assert_allclose(h,left+right+gate.params['table'][0,-1],atol=1e-9)
        p,r = softmax(left,axis=1),softmax(right,axis=1)
        factor=n*(p*r).sum(1)
        a,b=left.argmax(1),right.argmax(1)
        live=score[:,7]>=0
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            recorded=f['evidence'].reshape(len(q),4,n)
            np.testing.assert_allclose(recorded[:,3]-base,np.broadcast_to(np.log(factor[:,None]),base.shape),atol=1e-9)
        onehot=np.eye(n)
        for c,tx in enumerate(truth['roster']):
            role='known' if c<n else 'future' if c<26 else 'permanent'
            for t in np.unique(date):
                mask=(date==t)&(y==c)
                assert mask.sum()==24
                count=lambda z:int((mask&z).sum())
                writer.writerow((n,tx,t,role,int(mask.sum()),count(a==y),count(b==y),
                    count(base.argmax(1)==y),count(a==b),count((a==b)&(a==y)),
                    off_diagonal(onehot[a[mask]],onehot[b[mask]]),factor[mask].mean(),
                    n*off_diagonal(p[mask],r[mask]),count(live),count(live&(a==b)),
                    count(live&(ref==y)),count(score[:,3]>=0),count(score[:,5]>=0),
                    p[mask].max(1).mean(),r[mask].max(1).mean()))


if __name__=='__main__':
    analyze(sys.argv[1])
