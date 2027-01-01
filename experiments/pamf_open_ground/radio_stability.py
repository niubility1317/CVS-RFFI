"""Estimate transmitter stability and inter-radio spread using source cells only."""
import sys

import numpy as np

from . import radio_neighbors as audit, radio_variation
from .radio_realism import rms
from .source import SEED, SOURCE_RUN, require

BLOCKS = {'early': (120,165), 'middle': (165,210), 'late': (210,255)}
ROWS = list(BLOCKS)
DRAW = 2027010189
ARMS = ["real","phaseSpread","phase10","phase20","phase30","mid0","mid10","mid20","mid30","pair0","pair10","pair20","pair30"]
PARAMS = dict(zip(ARMS[1:], [(a,b) for a in (1.,.5,0.) for b in (0.,.1,.2,.3)]))


def validate(c):
    require(c['source_run']==SOURCE_RUN and c['role']=='V' and c['model_seed']==SEED
            and c['rows']==ROWS and c['arms']==ARMS and c['draw']==DRAW and c['replicas']==audit.N
            and c['epochs']==c['steps']==0 and c['held']==list(map(list,audit.FOLDS))
            and c['positions']=={k:list(v) for k,v in BLOCKS.items()} and c['scenes']==list(audit.SCENES),
            'Expected three disjoint source V blocks and all four-to-two folds')


def direction(cells,seed,n,method):
    """Share response-corrected deviations, preserving each local RMS before radial scaling."""
    require(method in PARAMS and cells.shape in ((15,4,256),(15,6,256)), 'Unknown source profile')
    a,b=PARAMS[method]
    k=cells.shape[1]
    delta=radio_variation.direction(cells,seed,n,'phaseSpread')
    if b:
        common=cells.mean(1)
        mean=common.mean(0)
        power=np.vdot(mean,mean).real
        require(power>1e-10, 'Missing common preamble')
        gain=(common@mean.conj())[:,None,None]/power
        require(np.min(abs(gain))>1e-4, 'Unobservable common preamble')
        consistent=gain*(delta/gain).mean(0,keepdims=True)
        mix=(1.-b)*delta+b*consistent
        delta=mix*(rms(delta)/rms(mix))
    return delta*np.sqrt((k+a)/(k+1))


def make(known,seed):
    require(known.shape==(15,4,45,256), 'Expected four reference devices only')
    cell=known[:,:,5:33].mean(2)
    common=cell.mean(1,keepdims=True)
    rng=np.random.default_rng(seed+2)
    order=np.stack([rng.permutation(48).reshape(audit.N,6) for _ in range(15)])
    noise=(known[:,:,33:]-cell[:,:,None]).reshape(15,48,256)[np.arange(15)[:,None,None],order]
    cases={}
    for key in ARMS[1:]:
        x=(common+direction(cell,seed,audit.N,key))[:,:,None]+noise
        cases[key]=(x/rms(x)).astype(np.complex64)
    return cases


if __name__=='__main__':
    row=sys.argv[1]
    require(row in ROWS, 'Unregistered source block')
    if sys.argv[2:]==['score']:
        audit.score(row,arms=ARMS)
    else:
        audit.predict(row,arms=ARMS,maker=make,position=BLOCKS[row],draw=DRAW+1000*ROWS.index(row))
