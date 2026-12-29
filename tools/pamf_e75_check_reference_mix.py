"""Validate the new registration sampler without model updates on frozen R49 outputs."""
from pathlib import Path
import sys
import csv
import json
import torch
import numpy as np
from types import SimpleNamespace

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from experiments.pamf_open_ground import mixed_reference as mix, boundary


def main():
    folder=Path(sys.argv[1])
    output=Path(sys.argv[2])
    plan=boundary.plan(5550)
    scenes=np.asarray([item[0] for item in plan])
    torch.set_num_threads(1)
    rows=[]
    for row in json.loads((folder/'status.json').read_text())['scored']:
        state=json.loads((folder/row/'freeze.json').read_text())
        for name in ('E50_open','p60b'):
            values=np.load(folder/row/(name+'.npy'),allow_pickle=False)
            noisy,clean=torch.utils.dlpack.from_dlpack(values)
            base=SimpleNamespace(plan=plan,real=noisy,virtual=None)
            plain=mix.MixedReferences(base,clean,0)
            full=mix.MixedReferences(base,clean,5)
            for n in (1,2,3,5):
                trial=mix.MixedReferences(base,clean,n)
                if n!=5:
                    for i in range(len(plan)):
                        actual=trial.batch(i)
                        unmodified=plain.batch(i)
                        reference=full.batch(i) if trial.mask[i] else unmodified
                        if not (torch.equal(actual,reference) and torch.equal(actual[30:],unmodified[30:])):
                            raise ValueError('Unmatched physical query or registration')
                else:
                    for i in range(len(plan)):
                        if not torch.equal(trial.batch(i)[30:],plain.batch(i)[30:]):
                            raise ValueError('Changed query on clean registration')
                for s in range(6):
                    mask=trial.mask[scenes==s]
                    if not (mask.reshape(-1,5).sum(1)==n).all():
                        raise ValueError('Imbalanced scene')
                    rows.append(dict(seed=state['seed'],frozen=name,scene=boundary.SCENES[1+s],
                                     clean_fraction=n/5,clean_episodes=int(mask.sum()),
                                     same_episodes=int((~mask).sum()),paired_queries=18*len(mask),
                                     changed_queries=0,optimizer_updates=0))
            print('MATCH',state['seed'],name,flush=True)
    if len(rows)!=144:
        raise ValueError('Missing frozen rows')
    with output.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__=='__main__':
    main()
