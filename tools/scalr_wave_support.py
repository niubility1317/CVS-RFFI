"""Reproduce the P01 support-only waveform hypothesis from saved registration banks."""
from pathlib import Path
import argparse
import csv

import numpy as np
from experiments.pamf_phase2_practical.milkr import scalr_wave as w


def standardize(x):
    x = x-x.mean(1,keepdims=True)
    return x/np.sqrt((x*x).mean((0,1),keepdims=True)).clip(min=1e-10)


def inspect(root,route,rx):
    r20 = '20261226-phase2-scalr-local-mix03-s2026092701-r20'
    r28 = '20261226-phase2-scalr-wave-mix03-s2026092701-r28'
    with np.load(root/r20/route/rx/'local-20.npz',allow_pickle=False) as a:
        y,ids = a['y'],a['ids']
        x = w.loc.blocks({k[2:]:a[k] for k in a.files if k.startswith('f_')})
        stage = a['version'].item()
    with np.load(root/r28/route/rx/'wave-20.npz',allow_pickle=False) as a:
        if a['stage'].item()!=stage or not stage.startswith(r20+'/'+route+'/'):
            raise ValueError('Mismatched source receiver or path')
        z = a['support']
    if not np.array_equal(y,np.repeat(np.arange(26),5)) or len(z)!=len(y):
        raise ValueError('Expected full K5 development support')
    g = w.kernels(z,z)
    layers = np.empty((len(y),26,12))
    outputs = np.empty((len(y),26,2,2))
    prototype = np.empty((len(y),26))
    for tr,te in w.physical_folds(y,ids):
        layers[te] = w.loc.Local.fit(x[tr],y[tr],'joint').predict(x[te])[0]
        params = w.fit_operators(g[:,tr][:,:,tr],y[tr],['joint'])
        held = g[:,te][:,:,tr]
        prototype[te] = held[0]@np.eye(26)[y[tr]]/4
        outputs[te] = w.evidence(held,*params).transpose(2,3,0,1)
    ref = standardize(layers).mean(2)
    phase,amplitude = standardize(outputs).mean(3).transpose(2,0,1)
    for name,s in [('pamf',ref),('phase_prototype',prototype),('phase_white',outputs[:,:,0,1]),
                   ('phase',phase),('spectrum',amplitude),('plus_spectrum',ref+.5*amplitude),
                   ('plus_both',ref+.25*(phase+amplitude))]:
        baseline = ref.argmax(1)==y
        hit = s.argmax(1)==y
        yield dict(route=route,rx=rx,method=name,n=len(y),correct=int(hit.sum()),
                   rescued=int((~baseline&hit).sum()),lost=int((baseline&~hit).sum()),
                   top3=int((np.argsort(-s,axis=1)[:,:3]==y[:,None]).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    rows = [row for route in ('S0Q0','S1Q1') for rx in ('1-1','14-7') for row in inspect(args.root,route,rx)]
    with args.output.open('x',encoding='utf8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    main()
