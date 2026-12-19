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
        pieces=[]
        for j in range(0,300,24):
            sl=slice(j,j+24)
            y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
            twin=s+rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
            x=clean[sl]
            label=read(x)[0].argmax(1)
            quiet=model.parent(s)
            current=[]
            observed=[]
            for sample in (y,twin):
                a=model.parent(sample)
                d,ctx,level=model.editor.edits(sample,a)
                features=m.statistics(sample,a,d,ctx,level)
                (g,g_code,gw),(h,h_code,hw)=[head(features,a,d) for head in model.editor.gains]
                oracle=r.calibration_targets((sample,a,s,quiet,x),side,d)
                observed.append(torch.stack((oracle,h_code),1))
                z0,_,base,original=read(a)
                baseline=z0.argmax(1)==label
                raw=read(sample)[0].argmax(1)==label
                left,right=d.unbind(1)
                wave=(a+left,a+right,a+left+right,a+.5*(left+right),
                      a+.5*right,a+.25*right,a+g,a+h)
                acts=[]
                for ii,t in enumerate(wave):
                    z,joint,branch,peak=read(t)
                    fixed=reader.r.classify_features(joint+(base-branch).mean(1))
                    hit=z.argmax(1)==label
                    reset=fixed.argmax(1)==label
                    change=peak!=original
                    moved=change.any(1)
                    positive=hit&~baseline
                    negative=~hit&baseline
                    w=(gw if ii==6 else hw) if ii>=6 else torch.zeros_like(gw)
                    item=dict(prior=baseline,raw=raw,restored=hit,fix=positive,harm=negative,
                              moved=moved,segments=change.sum(1),fix_moved=positive&moved,harm_moved=negative&moved,
                              swap_fix=reset&~hit,swap_harm=hit&~reset,removed_fix=positive&~reset,
                              removed_harm=negative&reset,frequency_sum=w[:,0].mean(1),local_sum=w[:,1].mean(1),
                              variation_sum=w.std(2).mean(1),rms_sum=((t-a)/rms(a)).abs().square().mean(1).sqrt())
                    acts.append(torch.stack(tuple(item.values()),1))
                current.append(torch.stack(acts,1))
            pieces.append(torch.stack(current).cpu())
            codepairs.append(torch.stack(observed).cpu())
        records=torch.cat(pieces,1)
        assert records.shape==(2,300,8,len(item)) and torch.isfinite(records).all()
        for draw,group in zip(("original","redraw"),records,strict=True):
            for i,k in enumerate(m.group(key)):
                row=dict(part="held",side=side,key=k,scene=view,draw=draw,n=300)
                row.update({f:float(v) if f.endswith("_sum") else int(v)
                            for f,v in zip(item,group[:,i].double().sum(0),strict=True)})
                assert row["restored"]==row["prior"]+row["fix"]-row["harm"]
                rows.append(row)
    codes=torch.cat(codepairs,1).view(2,6,300,2,16,8).double()
    assert codes.isfinite().all()
    for scene,view in enumerate([*b.VIEWS[1:],"six"]):
        t=codes[:,scene:scene+1] if scene<6 else codes
        for q,name in enumerate(("noise_power","channel_error","noise_error","cross_real","cross_imag",
                                 "channel_dot","noise_dot","noise_quadrature")):
            truth,estimate=t[...,q].unbind(3)
            a,e=[z.flatten() for z in (truth,estimate)]
            diff=truth[0]-truth[1]
            pred=estimate[0]-estimate[1]
            def corr(x,y):
                u,v=x-x.mean(),y-y.mean()
                return float((u*v).sum()/(u.norm()*v.norm()).clamp_min(1.e-12))
            rows.append(dict(part="latent",side=side,key=key,scene=view,field=name,n=len(a),
                       mse=float((a-e).square().mean()),variance=float(a.var(unbiased=False)),
                       r2=float(1-(a-e).square().sum()/(a-a.mean()).square().sum().clamp_min(1.e-12)),
                       correlation=corr(a,e),pair_correlation=corr(diff,pred),
                       pair_skill=float(1-(pred-diff).square().sum()/diff.square().sum().clamp_min(1.e-12))))
    reader.close()
    guard.end_reader(ref)
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
