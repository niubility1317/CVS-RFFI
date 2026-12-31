"""Transport multi-domain measured fingerprints without injecting a fixed pilot code."""
import sys

import numpy as np

from . import radio_realism as audit
from .source import SEED, SOURCE_RUN, require

ROWS = ['complex_radios']
PARENT = '20261231-phase1-pamf-radio-realism-wisig-s2026092701-r72'
REUSE = ['real', 'copy', 'tone', 'emp', 'isotropic']
VARIANTS = ['spread', 'phase', 'phaseSpread', 'quad45', 'quad60', 'quad90',
            'independent', 'independentSpread', 'oneTap', 'twoTap']
ARMS = REUSE + VARIANTS


def validate(c):
    require(c['rows']==ROWS and c['source_run']==SOURCE_RUN and c['model_seed']==SEED
            and c['role']=='V' and c['arms']==ARMS and c['reuse']==PARENT
            and c['held']==list(range(6)) and c['scenes']==list(audit.SCENES)
            and c['draw']==audit.DRAW and c['replicas']==audit.N
            and c['epochs']==c['steps']==0, 'Expected the fixed five-device generator test')


def direction(cells, seed, n, method):
    """A radio has one set of coefficients for every RX/day. Never rotate the common signal."""
    d,k,t=cells.shape
    require((d,t)==(15,256) and k in (4,5,6) and n%k==0 and method in VARIANTS,
            'Invalid training domains, identity count or radio family')
    tx=cells-cells.mean(1,keepdims=True)
    a=audit.coeff(k,n,seed,True)
    raw=a@tx
    # Under i.i.d. TX offsets, an unseen device minus the average of K independent
    # references has (1+1/K) variance, versus (1-1/K) for a centered reference.
    factor=np.sqrt((k+1)/(k-1))
    if method=='spread':
        return factor*raw
    rng=np.random.default_rng(seed+3)
    phase=np.exp(2j*np.pi*rng.random((n,1)))
    if method.startswith('phase'):
        return raw*phase*(factor if method.endswith('Spread') else 1.)
    if method.startswith('quad'):
        sign=rng.choice([-1.,1.],size=(n,1))
        return factor*raw*np.exp(1j*sign*np.deg2rad(int(method[4:])))
    b=audit.coeff(k,n,seed+4,True)
    side=b@tx
    if method.startswith('independent'):
        z=(raw+1j*side)/np.sqrt(2)
        return z*(factor if method.endswith('Spread') else 1.)
    # Test a short, causal delayed component. Do not delay or wrap the receiver window.
    lag=1 if method=='oneTap' else 2
    delayed=np.zeros_like(side)
    delayed[...,lag:]=side[...,:-lag]
    out=raw+phase*delayed
    return factor*out*(audit.rms(raw)/audit.rms(out))


def construct(known,seed):
    require(known.shape==(15,5,300,256),'Only the five non-held V transmitters are allowed')
    cells=known[:,:,5:75].mean(2)
    center=cells.mean(1,keepdims=True)
    draws=np.random.default_rng(seed+2)
    take=np.stack([draws.permutation(5*180)[:audit.N*6].reshape(audit.N,6) for _ in range(15)])
    pool=known[:,:,75:255]-cells[:,:,None]
    noise=pool.reshape(15,900,256)[np.arange(15)[:,None,None],take]
    values={}
    for key in VARIANTS:
        x=(center+direction(cells,seed,audit.N,key))[:,:,None]+noise
        values[key]=(x/audit.rms(x)).astype(np.complex64)
    return values


if __name__=='__main__':
    if sys.argv[2:]==['score']:
        audit.score(sys.argv[1], ARMS, PARENT, REUSE)
    else:
        audit.predict(sys.argv[1], ARMS, construct, PARENT, REUSE)
