"""Paired postprocessing of already frozen Phase1 V features, without refitting or IQ access."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

PANELS = ['tone','memory','rotated']
SEED = 2027010231


def packet_schedule():
    # Each gallery ID has 20 different positions and a fixed scene per packet.
    # The five-support reference is always a prefix of the twenty.
    rng = np.random.default_rng(SEED)
    scenes = 1+rng.random((15,6,4,6)).argsort(-1).reshape(15,6,24)[:,:,:20]
    measured = rng.random((15,6,20)).argsort(-1)[:,:,:18].reshape(15,6,3,6)
    radio = rng.random((15,90,6)).argsort(-1)
    return scenes,measured,radio


def unit(z):
    return z/np.linalg.norm(z,axis=-1,keepdims=True).clip(min=1e-12)


def predictions(real, virtual):
    """Six measured and 30 virtual identities per group. No repeated view of a packet per episode."""
    if real.shape!=(7,15,6,20,160) or virtual.shape!=(7,15,90,6,160):
        raise ValueError('Unexpected Phase1 validation bank')
    views,probes,radio = packet_schedule()
    cell = np.arange(15)[:,None,None]
    tx = np.arange(6)[None,:,None]
    refs = real[views,cell,tx,np.arange(20)]
    z = real[np.arange(1,7),cell[...,None],tx[...,None],probes]
    q = z.transpose(0,2,3,1,4)
    outsiders = virtual[np.arange(1,7),cell,np.arange(90)[None,:,None],radio]
    outsiders = outsiders.reshape(15,3,30,6,160).transpose(0,1,3,2,4)
    # Positions 0:5 and 0:20 are used on a different day from every probe.
    return (refs, q, outsiders)


def paired(refs,q,other,k,same_receiver):
    i,j=np.array([(a,b) for a in range(15) for b in range(15)
                  if a%3!=b%3 and (a//3==b//3)==same_receiver]).T
    gallery=unit(refs[:,:,:k].mean(2))[i,None,None]
    match=q[j]@gallery.swapaxes(-1,-2)
    absent=other[j]@gallery.swapaxes(-1,-2)
    return match,absent


def measure(match,absent,tau):
    """Rows have six different enrolled probes and 30 other transmitters per matched scene."""
    if match.shape[-2:]!=(6,6) or absent.shape!=(*match.shape[:-2],30,6):
        raise ValueError('Expected six registered and thirty unknown identities')
    if not np.isfinite(tau) or not np.isfinite(match).all() or not np.isfinite(absent).all():
        raise ValueError('Nonfinite source panel')
    own = match.diagonal(axis1=-2,axis2=-1)
    top = match.max(-1)
    impostor = absent.max(-1)
    credit = (own==top)/(match==top[...,None]).sum(-1)
    keep = top>=tau
    c=keep.mean()
    a=(credit*keep).mean()
    r=(impostor<tau).mean()
    higher=(top[...,None]>impostor[...,None,:]).mean(-1)
    tie=(top[...,None]==impostor[...,None,:]).mean(-1)
    rank=higher+.5*tie
    values=dict(B=credit.mean(),A=a,C=c,R=r,W=c-a,FR=1.-c,FAR=1-r,H=2*a*r/(a+r) if a+r else 0.,
                AUROC=rank.mean(),OSCR=(rank*credit).mean())
    return {k:float(v)*100 for k,v in values.items()}


def read_bank(root):
    def load(file):
        return json.loads((root/file).read_text(encoding='utf-8-sig'))
    f,p,m=map(load,['freeze.json','predicted.json','complete.json'])
    if not (f['row']==p['row']==m['row']=='source_open_s2026092701' and
            list(f['models'])==p['models'] and f['panels']==p['panels']==PANELS and
            f['draw']==p['draw']==2027010282 and f['updates']==f['V_updates']==f['U_reads']==f['target_reads']==0 and
            len(m['results'])==39*len(f['models'])):
        raise ValueError('Use complete Phase1 source panels only')
    for model,meta in f['models'].items():
        def get(name,shape):
            x=np.load(root/f'{model}_{name}.npy',allow_pickle=False,mmap_mode='r')
            if x.shape!=(int(np.prod(shape)),160):
                raise ValueError('Missing frozen features')
            return unit(x.reshape(*shape,160).astype(np.float64))
        measured=get('measured',(7,15,6,20))
        t=meta['thresholds']['native']
        for style in PANELS:
            bank=predictions(measured,get(style,(7,15,90,6)))
            for k in (5,20):
                for same in (True,False):
                    y,z=paired(*bank,k,same)
                    yield dict(model=model,style=style,k=k,reference='same_rx' if same else 'cross_rx',
                               days='different',pairs=len(y),tau=t,**measure(y,z,t))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    args=p.parse_args()
    rows=list(read_bank(args.folder))
    out=csv.DictWriter(sys.stdout,fieldnames=rows[0])
    out.writeheader()
    out.writerows(rows)
