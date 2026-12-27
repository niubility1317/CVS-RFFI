"""Paired date/identity energy accounting from a completed projected enrollment."""
import csv
import sys
import numpy as np

from experiments.osr import identity_guard as g
from experiments.osr.cycle_pair import cached_prefix
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from tools.osr_day_transfer import energy


def normalized(z):
    return z / np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1e-12)


def scatter(x):
    return x.mean(1).var(axis=0,ddof=1).sum()


def measure(z, operator):
    v, gain, _ = operator
    return z + ((z@v.T)*gain)@v


def analyze(config):
    cfg, _, root = runtime(config)
    assert cfg['verifier']=='identity_guard' and read(root/'summary/status.json')['complete']
    with np.load(root/'osr/pred-26.npz',allow_pickle=False) as f:
        ids=f['ids']
        assert tuple(f['arms'])==g.ARMS
    truth = read(root.parent/cfg['reference_run']/'private/truth.json')
    lookup = {r['id']:r for r in truth['queries']}
    assert len(ids)==len(lookup)==1728 and set(ids)==set(lookup)
    y, date = (np.array([lookup[i][k] for i in ids]) for k in ('y','day'))
    index = np.array([[np.flatnonzero((y==c)&(date==a)) for a in np.unique(date)] for c in range(36)])
    assert index.shape==(36,2,24)
    q = cached_prefix(root.parent/cfg['mirror_ref']/'prediction-input','query',ids)
    writer = csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow(('n','path','role','mode','before_unit','support','repeat','day','device',
                     'delta_support','delta_repeat','delta_day','delta_device','max_abs_error'))
    for n in cfg['stages']:
        model = g.Membership.load(root/'osr'/f'state-{n}.npz')
        assert model.names==tuple(truth['roster'][:n])
        x = model.gate.x
        original = g.day.mapping(model.gate.params,5,False)
        fixed = g.protect(x,original)
        for route in ('raw','dura'):
            for role, cut in (('known',slice(0,n)),('permanent',slice(26,None))):
                for mode,metric in (('day_soft',original),('protected',fixed)):
                    total = np.zeros(4)
                    removed = np.zeros((2,4))
                    error = np.zeros(2)
                    for (i,d), op in zip(g.w.VIEWS,metric,strict=True):
                        if d==64 or (i<21)!=(route=='raw'):
                            continue
                        a = x[:,:,i,:d].astype(float)
                        b = q[index[cut],i,:d].astype(float)
                        ref = np.r_[scatter(a),energy(b)]
                        total += ref
                        aa,bb = measure(a,op),measure(b,op)
                        for j,(applied,test) in enumerate(((aa,bb),(normalized(aa),normalized(bb)))):
                            difference = (applied-a).mean(1)
                            error[j] = max(error[j],np.max(abs(difference-difference[0])))
                            removed[j] += ref - np.r_[scatter(applied),energy(test)]
                    if mode=='protected':
                        assert error[0]<1e-10 and abs(removed[0,0])<1e-10
                    for j in (0,1):
                        writer.writerow((n,route,role,mode,int(j==0),*total,*removed[j],error[j]))


if __name__=='__main__':
    analyze(sys.argv[1])
