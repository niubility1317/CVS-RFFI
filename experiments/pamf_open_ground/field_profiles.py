"""Match short training field diversity while controlling overlap with measured transmitters."""
from pathlib import Path
import sys

import numpy as np

from . import radio_neighbors as audit, radio_realism as radio, radio_variation
from .radio_stability import BLOCKS, ROWS
from .source import require, read, SEED, SOURCE_RUN

BASE = '20270101-phase1-pamf-virtual-waveform-wisig-m3-r126'
DRAW = 2027010126
GRID = {f'proj{p}field{s}':[p/100, s/100] for p in (0,25,50,75) for s in (0,25,50,75) if p or s}
ARMS = ['real', 'phaseSpread', *GRID]


def validate(c):
    require(c['source_run']==SOURCE_RUN and c['role']=='V' and c['model_seed']==SEED
            and c['rows']==ROWS and c['arms']==ARMS and c['draw']==DRAW and c['replicas']==audit.N
            and c['epochs']==c['steps']==0 and c['held']==list(map(list,audit.FOLDS))
            and c['positions']=={k:list(v) for k,v in BLOCKS.items()} and c['scenes']==list(audit.SCENES)
            and c['reference']==BASE and c['parameters']==GRID, 'Invalid source field controls')


def components(cell, seed, n):
    """One full waveform and one independent short-field response per identity."""
    require((cell.shape,n) in (((15,4,256),8),((15,6,256),1728)),
            'Use four V devices or the six authorized L devices')
    mu = cell.mean(1,keepdims=True)
    measured = cell-mu
    raw = radio_variation.direction(cell,seed,n,'phaseSpread')
    outer = radio.perpendicular(raw,measured)
    field = radio.tone(mu[:,0],measured,seed+1,n)
    return raw,outer,field


def variant(parts, plan):
    raw,outer,field = parts
    require(plan in GRID.values() or plan==[0,0], 'Unregistered projection and STF proportion')
    p,s=plan
    v = raw
    if p:
        v = (1-p)*raw+p*outer
        # Retain each preexisting identity's norm and the measured between-device scale.
        v = v*(radio.rms(raw)/radio.rms(v).clip(1.e-10))
    return v+s*field


def make(known,seed):
    require(known.shape==(15,4,45,256),'Only four generating devices permitted')
    cell=known[:,:,5:33].mean(2)
    mu=cell.mean(1,keepdims=True)
    pieces=components(cell,seed,audit.N)
    rng=np.random.default_rng(seed+2)
    ix=np.stack([rng.permutation(48).reshape(audit.N,6) for _ in range(15)])
    noise=(known[:,:,33:]-cell[:,:,None]).reshape(15,48,256)[np.arange(15)[:,None,None],ix]
    cases={}
    for key,plan in GRID.items():
        x=(mu+variant(pieces,plan))[:,:,None]+noise
        cases[key]=(x/radio.rms(x)).astype(np.complex64)
    return cases


def controls(row,draw):
    # Reuse two immutable prediction blocks. Do not read earlier scores or query truth.
    folder=Path.cwd().parents[1]/'runs'/BASE/row
    f=read(folder/'freeze.json')
    p=read(folder/'predicted.json')
    require(f['row']==p['row']==row and f['seed']==SEED and f['model']==SOURCE_RUN
            and f['target_reads']==f['U_reads']==f['updates']==0 and f['draw']==draw
            and f['positions']==list(BLOCKS[row]) and p['scenes']==list(audit.SCENES)
            and p['folds']==f['folds']==list(map(list,audit.FOLDS))
            and f['arms']==p['arms'] and f['arms'][:2]==ARMS[:2], 'Wrong source-only reference')
    return {k:folder for k in ARMS[:2]}


if __name__=='__main__':
    row=sys.argv[1]
    require(row in ROWS, 'Unknown V block')
    if sys.argv[2:]==['score']:
        audit.score(row,arms=ARMS)
    else:
        draw=DRAW+1000*ROWS.index(row)
        audit.predict(row,arms=ARMS,maker=make,position=BLOCKS[row],draw=draw,reuse=controls(row,draw))
