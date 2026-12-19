"""Frozen source U only. Same-channel redraw on one side, all inference single packet."""
import sys,json
import numpy as np
import torch
from fit import load,policy
import peak_margin_run as r
import peak_margin as m
from detail_residual import rms
b=r.b


@torch.no_grad()
def probe(side,index):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    key=m.ARMS[index*8]
    p=b.RUNS/r.RUN/side/key
    meta=b.read(p/"frozen.json")
    assert all(meta[k]==v for k,v in r.metadata(side,key).items())
    model=load(p/"final.pt",m.Recovery(key,b.N[side])).eval().requires_grad_(False).cuda()
    ids=b.held_ids(side)
    assert len(ids)==len(np.unique(ids))==300
    clean=b.tensor(b.roles(side,"U_s")[0][ids])
    clean=clean/rms(clean)
    ref,exact,_=b.get_reader(side)
    guard=r.FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=r.FrozenReadout(side,ref)
    rows=[]
    codepairs=[]
    def read(v):
        z,joint,resp,peaks=r.readout(reader,exact,side,v,True)
        return z,joint,resp,peaks.argmax(-1)
    for scene,view in enumerate(b.VIEWS[1:]):
        data=np.load(b.source_parent(side)/"R0"/(view+".npy"),mmap_mode="r",allow_pickle=False)
        assert data.shape==(300,2 if side=='wisig' else 4,b.N[side])
        rng=torch.Generator(device="cuda").manual_seed(2026124391+scene)
        collected=[]
        for j in range(0,300,24):
            sl=slice(j,j+24)
            y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
            twin=s+rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
            x=clean[sl]
            label=read(x)[0].argmax(1)
            quiet=model.parent(s)
            values=[]
            for sample in (y,twin):
                a=model.parent(sample)
                d,ctx,level=model.editor.edits(sample,a)
                features=m.statistics(sample,a,d,ctx,level)
                oracle=r.calibration_targets((sample,a,s,quiet,x),side,d)
                heads=[head(features,a,d) for head in model.editor.gains]
                values.append((a,d,heads,oracle))
            diff=values[0][-1]-values[1][-1]
            codepairs.append(diff.square().cpu())
            for draw,(a,d,heads,oracle) in enumerate(values):
                baseline=read(a)[0].argmax(1)==label
                records=[]
                for i,(own,code,weights) in enumerate(heads):
                    head=model.editor.gains[i]
                    other=values[1-draw][2][i][1]
                    def decode(v):
                        gain=head.up(v).tanh().transpose(1,2)
                        interp=torch.nn.functional.interpolate(gain,size=a.size(1),mode="linear",align_corners=False)
                        return .5*d.sum(1)+m.project(a,(d*interp).sum(1,keepdim=True))[:,0]
                    hit=read(a+own)[0].argmax(1)==label
                    candidates=[("swap_all",other)]
                    if i==1:
                        for tag,v in [("swap_dot",other),("exact_dot",oracle)]:
                            copy=code.clone()
                            copy[:,:,6]=v[:,:,6]
                            candidates.append((tag,copy))
                        candidates.append(("exact_all",oracle))
                    for tag,v in candidates:
                        replacement=decode(v)
                        got=read(a+replacement)[0].argmax(1)==label
                        delta=(replacement-own)/rms(a)
                        cur=dict(prior=baseline,own=hit,changed=got,fix=~hit&got,harm=hit&~got,
                                 rms_sum=delta.abs().square().mean(1).sqrt())
                        records.append(torch.stack(tuple(cur.values()),1))
                collected.append(torch.stack(records,1).cpu())
        panel=torch.cat(collected)
        assert panel.shape==(600,5,6) and panel.isfinite().all()
        for i,tag in enumerate(("swap_all","swap_all","swap_dot","exact_dot","exact_all")):
            t=panel[:,i].double().sum(0)
            row=dict(part="swap",side=side,key=m.group(key)[6 if i==0 else 7],scene=view,action=tag,n=600,
                     **{k:float(v) if k.endswith("_sum") else int(v) for k,v in zip(cur,t,strict=True)})
            assert row["own"]+row["fix"]-row["harm"]==row["changed"]
            rows.append(row)
    energy=torch.cat(codepairs).reshape(6,300,16,8)
    for j,view in enumerate([*b.VIEWS[1:],"six"]):
        data=energy[j] if j<6 else energy
        for i,name in enumerate(("noise_power","channel_error","noise_error","cross_real","cross_imag",
                                 "channel_dot","noise_dot","noise_quadrature")):
            rows.append(dict(part="variance",side=side,key=key,scene=view,field=name,
                             target_difference_energy=float(data[...,i].double().mean())))
    reader.close()
    guard.end_reader(ref)
    print(json.dumps(rows,allow_nan=False))


if __name__=="__main__":
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
