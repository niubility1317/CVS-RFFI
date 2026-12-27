"""Paired TX resampling of the registered and unknown groups; print aggregate CSV."""
from pathlib import Path
import sys,csv
import numpy as np


def bootstrap(directory,arm="conditional_gain",control="exact_offset"):
    data=list(csv.DictReader((directory/'devices.csv').open(encoding='utf-8-sig')))
    out=[]
    rng=np.random.default_rng(20261227)
    def H(a,r):
        return np.divide(2*a*r,a+r,out=np.zeros_like(a),where=(a+r)>0)
    for n in (6,11,16,26):
        arms=(control,arm)
        values=[{v['tx']:v for v in data if v['arm']==key and int(v['n'])==n} for key in arms]
        if set(values[0])!=set(values[1]) or len(values[0])!=36:
            raise ValueError('Different enrollment or unknown identities')
        def take(k):
            return np.array([[float(w[tx][k]) for w in values] for tx,v in values[0].items() if v[k]!=''])
        a,r=take('A'),take('R')
        def boot(z):
            return z[rng.integers(0,len(z),size=(20000,len(z)))].mean(1)
        x,y=boot(a),boot(r)
        def diff(z):
            return (z[...,1]-z[...,0])*100
        for k,v,z in [('A',a.mean(0),x),('R',r.mean(0),y),('H',H(a.mean(0),r.mean(0)),H(x,y))]:
            lo,hi=np.quantile(diff(z),[.025,.975])
            out.append(dict(n=n,metric=k,delta_pp=diff(v),lo_pp=lo,hi_pp=hi))
    return out


if __name__=='__main__':
    rows=bootstrap(Path(sys.argv[1]),*sys.argv[2:])
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
