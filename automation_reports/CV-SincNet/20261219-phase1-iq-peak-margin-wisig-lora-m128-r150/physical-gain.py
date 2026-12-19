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
    def oracle_weight(edits,target):
        # Independent real gain for each complex template, constrained to [-0.5,1.5].
        # Solve the exact box-constrained two-column LS problem before interpolation/projection.
        left,right=m.tiles(edits[:,0]),m.tiles(edits[:,1])
        residual=m.tiles(target)
        def dot(u,v):
            return (u*v.conj()).real.mean(-1)
        p,q,r0=dot(left,left),dot(right,right),dot(left,right)
        u,v=dot(left,residual),dot(right,residual)
        ridge=.01*(p+q)+1.e-9
        p=p+ridge
        q=q+ridge
        u=u+.5*ridge
        v=v+.5*ridge
        det=p*q-r0.square()
        assert (det>0).all()
        clip=lambda a:a.clamp(-.5,1.5)
        pairs=[(clip((q*u-r0*v)/det),clip((p*v-r0*u)/det))]
        for b0 in [-.5,1.5]:
            ones=torch.full_like(p,b0)
            pairs.extend(((ones,clip((v-b0*r0)/q)),(clip((u-b0*r0)/p),ones)))
        pairs.append((torch.full_like(p,.5),torch.full_like(q,.5)))
        losses=torch.stack([p*x*x+q*y*y+2*r0*x*y-2*u*x-2*v*y for x,y in pairs])
        winner=losses.argmin(0,keepdim=True)
        return torch.stack([torch.stack(c).gather(0,winner).squeeze(0) for c in zip(*pairs)],1)

    def decode(a,d,weights):
        interp=torch.nn.functional.interpolate(weights-.5,size=a.size(1),mode="linear",align_corners=False)
        return a+.5*d.sum(1)+m.project(a,(d*interp).sum(1,keepdim=True))[:,0]
    modes=("half","student","channel_noise","paired_iq")
    for scene,view in enumerate(b.VIEWS[1:]):
        data=np.load(b.source_parent(side)/"R0"/(view+".npy"),mmap_mode="r",allow_pickle=False)
        rng=torch.Generator(device="cuda").manual_seed(2026124391+scene)
        runs=[]
        for j in range(0,300,24):
            sl=slice(j,j+24)
            y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
            twin=s+rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
            x=clean[sl]
            label=read(x)[0].argmax(1)
            quiet=model.parent(s)
            for sample in (y,twin):
                a=model.parent(sample)
                d,ctx,level=model.editor.edits(sample,a)
                features=m.statistics(sample,a,d,ctx,level)
                pred,_,hw=model.editor.gains[1](features,a,d)
                baseline=read(a)[0].argmax(1)==label
                h=a+pred
                orig=read(h)[0].argmax(1)==label
                scale=rms(a)
                goal=r.normalized_target(side,x,a)
                stable=r.normalized_target(side,quiet,a)
                full=oracle_weight(d/scale[:,None],(goal-a)/scale)
                def fit1(w,t):
                    template=m.tiles(w/scale)
                    signal=m.tiles(t/scale)
                    energy=template.abs().square().mean(-1)
                    ridge=.01*energy+1.e-9
                    return (((template*signal.conj()).real.mean(-1)+.5*ridge)/(energy+ridge)).clamp(-.5,1.5)
                split=torch.stack((fit1(d[:,0],goal-stable),fit1(d[:,1],stable-a)),1)
                records=[]
                for mode,w in zip(modes,(torch.full_like(hw,.5),hw,split,full),strict=True):
                    wave=decode(a,d,w) if mode!="student" else h
                    ok=read(wave)[0].argmax(1)==label
                    err=lambda z:((z-goal)/scale).abs().square().mean(1)
                    cols=dict(prior=baseline,student=orig,hit=ok,won=ok&~orig,lost=~ok&orig,
                              wave_error=err(wave),student_error=err(h),anchor_error=err(a),
                              better_iq=err(wave)<err(h),rms=(((wave-h)/scale).abs().square().mean(1)).sqrt(),
                              freq=w[:,0].mean(-1),local=w[:,1].mean(-1),variation=w.std(-1).mean(-1),
                              boundary=((w<=-.5)|(w>=1.5)).float().mean((1,2)))
                    records.append(torch.stack(tuple(cols.values()),1))
                runs.append(torch.stack(records,1).cpu())
        values=torch.cat(runs).double()
        assert values.shape==(600,4,len(cols)) and values.isfinite().all()
        for i,mode in enumerate(modes):
            row=dict(side=side,key=m.group(key)[7],scene=view,mode=mode,n=600)
            row.update({k:float(v) for k,v in zip(cols,values[:,i].sum(0),strict=True)})
            assert row['hit']==row['student']+row['won']-row['lost']
            rows.append(row)
    reader.close()
    guard.end_reader(ref)
    print(json.dumps(rows,allow_nan=False))


if __name__=="__main__":
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
