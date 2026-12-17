"""Controlled cuts of the same source observations. No simulated edge samples."""
import numpy as np
import torch
import bindings as b
from iq_inverse import power
from motion_field import CUTS,describe


def peak(ref,moving,cut,shared=False):
    # Positive peak means that the moving signal lags the reference.
    n=ref.size(1)
    radius=32 if shared else 56
    middle=64+(cut if shared else 0)
    a=ref.unfold(1,n-128,1)[:,middle-radius:middle+radius+1]
    b0=moving[:,None,64+cut:n-64+cut]
    local=(a.conj()*b0).reshape(len(ref),len(a[0]),-1,32)
    c=power(local.sum(3)).sum(2)
    d=(power(a).reshape_as(local).sum(3)*power(b0).reshape(len(ref),1,-1,32).sum(3)).sum(2)
    quality=c/d.clamp_min(1.e-10)
    return radius-quality.argmax(1)


@torch.no_grad()
def evaluate(side,net,dest):
    clean=b.tensor(b.roles(side,"U_s")[0][b.held_ids(side)])
    clean=clean/power(clean).mean(1,True).sqrt()
    if len(clean)!=300:
        raise ValueError("Expected a reserved source panel")
    rows=[]
    for v in b.VIEWS[1:]:
        data=np.load(b.source_parent(side)/"R0"/(v+".npy"),mmap_mode="r",allow_pickle=False)
        pieces=[]
        for start in range(0,len(clean),16):
            sl=slice(start,start+16)
            y=b.tensor(data[sl,0])
            s=b.tensor(data[sl,1])
            x=clean[sl]
            z=net.base(y)
            measurements=[]
            for cut in CUTS:
                logit=net.head(describe(y,z,cut))[1].mean(0)
                measurements.append(torch.stack((peak(x,x,cut),peak(x,y,cut),peak(x,s,cut),peak(x,z,cut),
                                      peak(z,y,cut,True),logit.argmax(1)),1))
            pieces.append(torch.stack(measurements,1).cpu())
        actual=torch.cat(pieces)
        for i,cut in enumerate(CUTS):
            record=dict(scene=v,cut=cut,n=len(actual),known_cut=int((actual[:,i,5]==i).sum()))
            for j,name in enumerate(("clean","observed","signal","anchor","relative")):
                m=actual[:,i,j]
                difference=m-actual[:,0,j]
                record[name]=dict(median=int(m.median()),zero=int((m==0).sum()),within_one=int((m.abs()<=1).sum()),
                                  unchanged=int((difference==0).sum()),tracks=int((difference==-cut).sum()),
                                  near=int(((difference+cut).abs()<=1).sum()))
            rows.append(record)
        print("MEASURED_CUTS",side,v,len(actual),flush=True)
    b.save(dest/"cuts.json",rows)
