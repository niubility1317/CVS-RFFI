"""Within- and between-device trace retention on registered target support only."""
import csv
import sys
from pathlib import Path
import numpy as np
from experiments.osr.named_nuisance import Membership


def scatter(K,n):
    Y=np.repeat(np.eye(n),5,axis=0)
    H=Y@Y.T/5
    between=H-1./len(H)
    within=np.eye(len(H))-H
    return np.stack([np.einsum('ij,vji->v',g,K)/len(H) for g in (within,between)])


def evaluate(folder):
    rows=[]
    for n in (6,11,16,26):
        gate=Membership.load(folder/f'state-{n}.npz').gate
        model=gate.direction
        fields=['spectrum','pamf','patch','tail','phase_amplitude','phase_complex']
        kernels=(gate.gram,*np.split(model.gram,2))
        base=scatter(kernels[0],n)
        for method,K in zip(['original','quality_project','quality_residual'],kernels,strict=True):
            current=scatter(K,n)
            leakage=np.abs(K@model.h).max(1)
            for j,name in enumerate(fields):
                rows.append(dict(n=n,model=method,field=name,within=current[0,j],between=current[1,j],
                                 within_ratio=current[0,j]/base[0,j],between_ratio=current[1,j]/base[1,j],
                                 quality_residual=leakage[j]))
    return rows


if __name__=='__main__':
    result=evaluate(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(result)
