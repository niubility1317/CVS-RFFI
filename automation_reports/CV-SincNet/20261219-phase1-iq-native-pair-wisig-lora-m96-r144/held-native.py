"""Two noise realizations on disjoint source U packets. No adaptation, no test labels."""
import sys,json
import numpy as np
import torch
from torch.nn import functional as F
import native_pair_run as r
import native_pair as m
from fit import policy,load
from fingerprint_preserve import FrozenReadout,SEQ,margin
from detail_residual import rms
b=r.b


@torch.no_grad()
def probe(side,index):
    if side=='wisig':
        import rx_run
        rx_run.bind()
    ids=b.held_ids(side)
    assert len(ids)==len(np.unique(ids))==300
    x=b.tensor(b.roles(side,'U_s')[0][ids])
    x=x/rms(x)
    models=[]
    for lead in m.ARMS[::8]:
        p=b.RUNS/r.RUN/side/lead
        meta=b.read(p/'frozen.json')
        assert all(meta[k]==v for k,v in r.metadata(side,lead).items())
        model=load(p/'final.pt',m.Recovery(lead,b.N[side])).eval().requires_grad_(False)
        if not models:
            base=model.parent
        else:
            a,b0=base.state_dict(),model.parent.state_dict()
            assert a.keys()==b0.keys() and all(torch.equal(a[k],b0[k]) for k in a)
        model.parent=torch.nn.Identity()
        models.append(model.cuda())
    base.cuda()
    ref,exact,_=b.get_reader(side)
    guard=r.FrozenStudy('FG04')
    guard.begin_reader(ref)
    reader=FrozenReadout(side,ref)
    view=b.VIEWS[index+1]
    data=np.load(b.source_parent(side)/'R0'/(view+'.npy'),mmap_mode='r',allow_pickle=False)
    assert data.shape==(300,2 if side=='wisig' else 4,b.N[side])
    rng=torch.Generator(device='cuda').manual_seed(2026123690+index)
    storage={k:[] for k in m.ARMS}
    def swap(t):
        return torch.cat(t.chunk(2)[::-1])
    def read(wave):
        z,_,f,*_=reader(exact(wave))
        return z,F.normalize(f[:,:,SEQ],dim=-1)
    for j in range(0,300,16):
        sl=slice(j,j+16)
        y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
        twin=s+rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
        observed=torch.cat((y,twin))
        clean,cf=read(torch.cat((x[sl],x[sl])))
        target=clean.argmax(1)
        a=base(observed)
        prior,pf=read(a)
        initial=prior.argmax(1)==target
        gap0=margin(prior,target)
        dist0=(1.-(pf*cf).sum(-1)).mean(1)
        reference=torch.cat((s,s))
        quiet=base(reference)
        raw,rfeat=read(observed)
        raw_hit=raw.argmax(1)==target
        for model in models:
            waves,basic,aux,m1,m2=model.editor(observed,a)
            assert torch.equal(waves[:,0],observed)
            values=m.utility(basic,aux)
            logits,feat=read(waves[:,1:].flatten(0,1))
            logits=logits.unflatten(0,(len(a),2))
            feat=feat.unflatten(0,(len(a),2))
            acts=torch.cat((prior[:,None],raw[:,None],logits),1)
            seq=torch.cat((pf[:,None],rfeat[:,None],feat),1)
            agree=acts.argmax(2)==target[:,None]
            avail=agree[:,1:].any(1)&~initial
            candidates=torch.cat((a[:,None],waves),1)
            grid=torch.arange(len(a),device=a.device)
            effect=.5*(r.support(acts[:,1:],target[:,None])-r.support(prior,target)[:,None]+
                       agree[:,1:].float()-initial[:,None].float())
            change=effect-swap(effect)
            useful=(change.abs()>.02)
            noise=(r.replay.blocks(observed-reference)/(r.replay.blocks(reference)+1.e-6)).log1p().clamp_max(5.)
            post=(r.replay.blocks(a-quiet)/(r.replay.blocks(quiet)+1.e-6)).log1p().clamp_max(5.)
            scale=rms(observed)
            native_err=r.energy((waves[:,1]-reference)/scale)
            raw_err=r.energy((observed-reference)/scale)
            for i,key in enumerate(m.group(model.key)):
                picked=m.select(key,values)
                exchanged=swap(picked)
                hit=agree[grid,picked]
                swapped=agree[grid,exchanged]
                restored=candidates[grid,picked]
                f=seq[grid,picked]
                dist=(1.-(f*cf).sum(-1)).mean(1)
                gain=margin(acts[grid,picked],target)-gap0
                selected_score=values[:,:,int(i>=5)]
                ordered=(selected_score-swap(selected_score))*change>0
                cols=dict(prior=initial,raw=raw_hit,restored=hit,fix=hit&~initial,harm=initial&~hit,
                          raw_opportunity=~initial&raw_hit,raw_saved=hit&~initial&raw_hit,
                          sacrificed=initial&~hit&~raw_hit,both_fix=hit&~initial&~raw_hit,
                          both_harm=~hit&initial&raw_hit,available=avail,retained=avail&hit,
                          no_change=picked==0,literal=picked==1,native=picked==2,detail=picked==3,
                          switch=picked!=exchanged,swap_hit=swapped,won_swap=hit&~swapped,lost_swap=~hit&swapped,
                          useful=useful.sum(1),ordered=(useful&ordered).sum(1),
                          toward=(dist<dist0-1.e-6),gap_down_closer=(dist<dist0-1.e-6)&(gain<0),
                          raw_noise_sum=raw_err,native_noise_sum=native_err,
                          level_sum=(m1-noise).abs().mean(1),post_sum=(m2-post).abs().mean(1),
                          distance_sum=dist,prior_distance_sum=dist0,gap_sum=gain,
                          change_sum=r.energy((restored-a)/rms(a)).sqrt())
                storage[key].append(torch.stack(torch.stack(tuple(cols.values()),1).chunk(2)).cpu())
    reader.close()
    guard.end_reader(ref)
    rows=[]
    for key,parts in storage.items():
        t=torch.cat(parts,1)
        assert t.shape==(2,300,len(cols)) and torch.isfinite(t).all()
        for draw,part in zip(('original','redraw'),t,strict=True):
            row=dict(side=side,key=key,scene=view,draw=draw,n=len(part))
            row.update({k:float(v) if k.endswith('_sum') else int(v) for k,v in zip(cols,part.double().sum(0),strict=True)})
            assert row['restored']-row['prior']==row['fix']-row['harm']
            assert row['raw_saved']+row['both_fix']==row['fix']==row['retained']
            assert row['sacrificed']+row['both_harm']==row['harm']
            rows.append(row)
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
