"""No fitting. Frozen waveform decomposition on held U with an independent second noise draw."""
import json,sys
import numpy as np
import torch
from torch.nn import functional as F
import complex_wave_run as r
import complex_wave as m
from fit import policy,load
b=r.b

@torch.no_grad()
def evaluate(side,index):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    ids=b.held_ids(side)
    assert len(ids)==len(np.unique(ids))==300
    clean=b.tensor(b.roles(side,"U_s")[0][ids])
    clean=clean/m.rms(clean)
    models={}
    for k in m.ARMS[::4]:
        root=b.RUNS/r.RUN/side/k
        meta=b.read(root/"frozen.json")
        assert all(meta[field]==v for field,v in r.metadata(side,k).items())
        obj=load(root/"final.pt",m.Recovery(k,b.N[side])).eval().requires_grad_(False)
        if k==m.ARMS[0]:
            base=obj.parent
        else:
            old=base.state_dict()
            cur=obj.parent.state_dict()
            assert old.keys()==cur.keys() and all(torch.equal(old[q],cur[q]) for q in cur)
        models[k]=obj.editor.cuda()
    base.cuda()
    ref,exact,project=b.get_reader(side)
    guard=r.FrozenStudy("FG04")
    guard.begin_reader(ref)
    reader=r.FrozenReadout(side,ref)
    view=b.VIEWS[1:][index]
    data=np.load(b.source_parent(side)/'R0'/(view+'.npy'),mmap_mode="r",allow_pickle=False)
    assert data.shape==(300,2 if side=="wisig" else 4,b.N[side])
    rng=torch.Generator(device="cuda").manual_seed(2026123690+index)
    store={lead:[] for lead in models}
    for start in range(0,300,16):
        sl=slice(start,start+16)
        x=clean[sl]
        y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
        twin=s+m.rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
        xlog,xf=r.seq_read(reader,exact,x)
        _,qf=r.seq_read(reader,exact,base(s))
        both=torch.cat((y,twin))
        a=base(both)
        logits,af=r.seq_read(reader,exact,a)
        proj_base=r.seq_read(reader,project,a)[0].argmax(1)
        def dup(v):
            return torch.cat((v,v))
        def swap(v):
            return torch.cat(v.chunk(2)[::-1])
        tgt=dup(xlog.argmax(1))
        center=.5*(dup(qf)+swap(af))
        common=8.*(dup(xf)-center).mean(1)
        transient=8.*(center-af).mean(1)
        target=r.normalized_target(side,dup(x),a)
        scale=m.rms(a)
        def distance(features):
            return (1.-(features*dup(xf)).sum(-1)).mean(1)
        def error(wave):
            return r.energy((wave-target)/scale)
        for lead,net in models.items():
            edits,ctrl,h0,h1,level=net(both,a)
            total=edits.sum(1)
            amount=m.fraction(ctrl)
            options=torch.cat((edits,total[:,None],(amount[:,None]*total)[:,None],
                               (swap(amount)[:,None]*total)[:,None]),1)
            waves=a[:,None]+options
            records=[r.seq_read(reader,exact,q) for q in waves.flatten(0,1).split(64)]
            pred,f=[torch.cat(t).unflatten(0,(len(a),5)) for t in zip(*records,strict=True)]
            pred_class=pred.argmax(2)
            projected=torch.cat([r.seq_read(reader,project,q)[0].argmax(1) for q in waves.flatten(0,1).split(48)])
            proj_class=projected.view(len(a),5)
            correct=pred_class==tgt[:,None]
            start_hit=logits.argmax(1)==tgt
            features=(1.-(f*dup(xf)[:,None]).sum(-1)).mean(2)
            physical=((waves-target[:,None])/scale[:,None]).abs().square().mean(2)
            strength=(options/scale[:,None]).abs().square().mean(2).sqrt()
            coherence=(edits[:,0]*edits[:,1].conj()).real.mean(1)
            coherence=coherence/(m.rms(edits[:,0])*m.rms(edits[:,1])).flatten().clamp_min(1.e-9)
            stats=torch.cat((start_hit[:,None].float(),correct.float(),strength,features,physical,
                torch.stack((amount,coherence,distance(af),error(a),
                             F.cosine_similarity(common,h0,dim=1),
                             F.cosine_similarity(transient,h1,dim=1),
                             (level-(r.replay.blocks(both-dup(s))/(r.replay.blocks(dup(s))+1.e-6)).log1p().clamp_max(5.)).abs().mean(1),
                             r.energy((edits[:,0]-swap(edits[:,0]))/scale).sqrt(),
                             r.energy((edits[:,1]-swap(edits[:,1]))/scale).sqrt()),1)),1)
            native_effect=correct.long()-start_hit.long()[:,None]
            projected_effect=(proj_class==tgt[:,None]).long()-(proj_base==tgt).long()[:,None]
            stats=torch.cat((stats,(proj_base!=logits.argmax(1)).float()[:,None],
                (pred_class!=proj_class).float(),(native_effect!=projected_effect).float(),
                projected_effect.float()),1)
            assert stats.shape==(len(a),46) and stats.isfinite().all()
            store[lead].append(torch.stack(stats.chunk(2)).cpu())
    reader.close()
    guard.end_reader(ref)
    rows=[]
    for lead,parts in store.items():
        t=torch.cat(parts,1)
        base=t[:,:,0].bool()
        hit=t[:,:,1:6].bool()
        amplitude=t[:,:,6:11]
        for ix,key in enumerate(m.group(lead)):
            def n(z):
                return int(z.sum())
            action=hit[:,:,ix]
            mean=lambda z:float(z.double().mean())
            active=amplitude[:,:,ix]>1.e-7
            f=action&~base
            h=base&~action
            rows.append(dict(side=side,scene=view,key=key,lead=lead,n=300,
              prior=n(base[0]),restored=n(action[0]),fix=n(f[0]),harm=n(h[0]),net=n(f[0])-n(h[0]),
              fresh_prior=n(base[1]),fresh_fix=n(f[1]),fresh_harm=n(h[1]),fresh_net=n(f[1])-n(h[1]),
              swap_net=n(hit[0,:,4])-n(base[0]),active=n(active[0]),fresh_active=n(active[1]),
              opportunity=n(~base[0]&hit[0,:,:3].any(1)),missed=n(~base[0]&hit[0,:,:3].any(1)&~action[0]),
              both_wrong=n(~base[0]&~base[1]),both_fixed=n(f[0]&f[1]),flip=n((f[0]&h[1])|(h[0]&f[1])),
              prior_mismatch=n(t[:,:,30]),output_mismatch=n(t[:,:,31+ix]),effect_mismatch=n(t[:,:,36+ix]),
              projected_net=n(t[:,:,41+ix]),native_net=n(f)-n(h),
              rms=mean(amplitude[:,:,ix]),rms95=float(torch.quantile(amplitude[:,:,ix].flatten(),.95)),
              sequence=mean(t[:,:,11+ix]),sequence_anchor=mean(t[:,:,23]),
              aligned_mse=mean(t[:,:,16+ix]),aligned_mse_anchor=mean(t[:,:,24]),
              weight=mean(t[:,:,21]),weight_shift=mean((t[0,:,21]-t[1,:,21]).abs()),
              correction_cosine=mean(t[:,:,22]),stable_cosine=mean(t[:,:,25]),local_cosine=mean(t[:,:,26]),
              noise_error=mean(t[:,:,27]),stable_drift=mean(t[:,:,28]),local_drift=mean(t[:,:,29])))
    print(json.dumps(rows,allow_nan=False))

if __name__=="__main__":
    policy()
    evaluate(sys.argv[1],int(sys.argv[2]))
