"""Check the repeatability of enrollment preferences using disjoint packet pairs."""
import csv
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax

from experiments.osr import cohort_preference as model


def paired_reference(x,i,j,scale):
    # Only the PA block is needed. Center each path using the template half alone.
    n=len(x)
    scores=[]
    for a,b in ((i,j),(j,i)):
        probe,center=x[:,a],x[:,b]
        origin=center.mean(0)
        left=model.branch.unit(probe-origin)
        right=model.branch.unit(center-origin)
        scores.append(scale*sum(left[:,k]@right[:,k].T for k in (0,1))/2.)
    result=np.zeros((n,n))
    for k in range(n):
        keep=np.arange(n)!=k
        z=np.stack(scores)[:,keep][:,:,keep]
        z[:,np.eye(n-1,dtype=bool)]=-np.inf
        result[k,keep]=softmax(z,axis=2).mean((0,1))
    return result


def run(src,dest):
    rows=[]
    for n in (6,11,16,26):
        state=model.Membership.load(src/f'state-{n}.npz').gate
        scale=state.params[f'mix_{n}'][1,4]
        a,b,_=model.branch.BLOCKS
        x=model.branch.unfold(state.x)[...,a:a+b].astype(float)
        uniform=(1.-np.eye(n))/(n-1)
        halves={k:paired_reference(x,*k,scale)-uniform for k in combinations(range(5),2)}
        for i,j in combinations(halves,2):
            if set(i)&set(j):
                continue
            left,right=halves[i],halves[j]
            energy=(np.square(left).sum()+np.square(right).sum())/(2*n)
            inner=(left*right).sum()/n
            norm=np.linalg.norm(left)*np.linalg.norm(right)
            cosine=n*inner/norm if norm else ''
            # Compare errors when using the opposite pair vs the uniform reference.
            gain=energy-np.square(left-right).sum()/n
            np.testing.assert_allclose(gain,2*inner-energy,atol=1e-14)
            rows.append([n,*i,*j,scale,energy,inner,cosine,gain])
    assert len(rows)==60
    with (dest/'split_preferences.csv').open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['n','a1','a2','b1','b2','scale','energy','shared','cosine','mse_gain'])
        w.writerows(rows)


if __name__=='__main__':
    run(*(Path(v) for v in sys.argv[1:]))
