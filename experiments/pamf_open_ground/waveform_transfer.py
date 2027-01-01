"""Four-transmitter source generator comparisons with two held-out validation devices."""
import sys

import numpy as np

from . import radio_neighbors as audit, radio_realism as radio, radio_variation
from .radio_stability import BLOCKS, ROWS
from .source import SEED, SOURCE_RUN, require

DRAW = 2027010126
STYLES = ('phaseSpread', 'tone', 'stable', 'sibling')
MODES = ('', 'Gain', 'Local')
ARMS = ['real'] + [style + mode for style in STYLES for mode in MODES]


def validate(c):
    require(c['source_run']==SOURCE_RUN and c['role']=='V' and c['model_seed']==SEED
            and c['rows']==ROWS and c['arms']==ARMS and c['draw']==DRAW and c['replicas']==audit.N
            and c['epochs']==c['steps']==0 and c['held']==list(map(list,audit.FOLDS))
            and c['positions']=={k:list(v) for k,v in BLOCKS.items()} and c['scenes']==list(audit.SCENES),
            'Fixed E50, three V blocks and all 15 holdout pairs required')


def direction(samples, n, seed, style):
    """One parameter vector per identity, shared over the 15 receiver/day conditions."""
    d, k, m, length = samples.shape
    require((d,length)==(15,256) and (k,m) in ((4,28),(6,70))
            and n%k==0 and style in STYLES, 'Unmatched measured profiles')
    cell = samples.mean(2)
    mu = cell.mean(1, keepdims=True)
    tx = cell-mu
    if style=='tone':
        return .75*tx[:, np.arange(n)%k] + radio.tone(mu[:,0], tx, seed+1, n)
    if style=='phaseSpread':
        return radio_variation.direction(cell, seed, n, style)
    half = .5*(samples[:,:,::2].mean(2)-samples[:,:,1::2].mean(2))
    half -= half.mean(1,keepdims=True)
    def power(v):
        return np.mean(abs(v)**2, axis=(1,2), keepdims=True)
    anchor = mu.mean(0,keepdims=True)
    gain = (mu*anchor.conj()).sum(2,keepdims=True)/np.sum(abs(anchor)**2)
    require(np.isfinite(gain).all() and np.min(abs(gain))>1.e-5,'Unobservable common response')
    aligned = (tx/gain).reshape(5,3,k,256).mean(1)
    other = (aligned.sum(0,keepdims=True)-aligned)/4
    prior = gain*np.repeat(other,3,axis=0)
    shrink = np.minimum(1.,power(half)/np.maximum(power(tx-prior),1.e-12))
    reliable = tx+shrink*(prior-tx)
    coefficients = radio.coeff(k,n,seed,True)
    phase = np.exp(2j*np.pi*np.random.default_rng(seed+1).random((n,1)))
    delta = (coefficients*phase)@reliable
    if style=='sibling':
        # Force separation from measured devices while retaining a real family component.
        transverse = radio.perpendicular(delta,tx)
        require(np.min(radio.rms(transverse))>1.e-9, 'Missing independent signal component')
        owner = tx[:,np.arange(n)%k]
        delta = .6*owner + .8*transverse*radio.rms(owner)/radio.rms(transverse)
    return delta*np.sqrt(((k+1)/(k-1))*power(tx)/np.maximum(power(delta),1.e-24))


def transport(packet, center, replacement, mode):
    """Keep the measured packet residual. Transport a TX change through its estimated gain."""
    require(mode in MODES and packet.shape==center.shape and packet.shape[-1]==256,
            'Mismatched source donor packet or mean')
    if mode=='':
        return replacement + (packet-center)
    def inner(v):
        if mode=='Gain':
            return v.sum(-1,keepdims=True)
        # Centered 21-sample window with clipped ends; no wraparound or delay insertion.
        padded = np.pad(v, [(0,0)]*(v.ndim-1)+[(11,10)])
        total = np.cumsum(padded,axis=-1)
        return total[...,21:]-total[...,:-21]
    gain = inner(packet*center.conj())/np.maximum(inner(abs(center)**2),1.e-8)
    return packet + gain*(replacement-center)


def make(known, seed):
    require(known.shape==(15,4,45,256),'Only four generating identities from one V block')
    training = known[:,:,5:33]
    cell = training.mean(2)
    common = cell.mean(1,keepdims=True)
    rng = np.random.default_rng(seed+2)
    order = np.stack([rng.permutation(48).reshape(audit.N,6) for _ in range(15)])
    d = np.arange(15)[:,None,None]
    packets = known[:,:,33:].reshape(15,48,256)[d,order]
    parent = cell[d,order//12]
    cases = {}
    for style in STYLES:
        dest = common + direction(training,audit.N,seed,style)
        for mode in MODES:
            y = transport(packets,parent,dest[:,:,None],mode)
            cases[style+mode] = (y/radio.rms(y)).astype(np.complex64)
    return cases


if __name__=='__main__':
    row=sys.argv[1]
    require(row in ROWS,'Unregistered source fold')
    if sys.argv[2:]==['score']:
        audit.score(row,arms=ARMS)
    else:
        audit.predict(row,arms=ARMS,maker=make,position=BLOCKS[row],draw=DRAW+1000*ROWS.index(row))
