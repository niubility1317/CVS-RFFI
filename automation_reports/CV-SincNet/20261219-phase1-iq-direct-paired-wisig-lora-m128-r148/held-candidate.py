"""Source-only discrimination of corrections versus damage, fixed weights."""
import json,sys
import torch
import numpy as np
from fit import policy,load
import direct_paired_run as r
import direct_paired as m
from detail_residual import rms
from fingerprint_preserve import margin
b=r.b


def auc(x,y):
    # Tie-aware probability of one recovery scoring higher than one harmful change.
    pos=x[y==1].double()
    neg=x[y==-1].double()
    if len(pos)==0 or len(neg)==0:return None
    return float(((pos[:,None]>neg).double()+.5*(pos[:,None]==neg).double()).mean())


@torch.no_grad()
def probe(side,index):
    if side=='wisig':
        import rx_run
        rx_run.bind()
    key=m.ARMS[index*8]
    p=b.RUNS/r.RUN/side/key
    meta=b.read(p/'frozen.json')
    assert all(meta[k]==v for k,v in r.metadata(side,key).items())
    model=load(p/'final.pt',m.Recovery(key,b.N[side])).eval().requires_grad_(False).cuda()
    ids=b.held_ids(side)
    assert len(ids)==len(np.unique(ids))==300
    clean=b.tensor(b.roles(side,'U_s')[0][ids])
    clean=clean/rms(clean)
    ref,exact,_=b.get_reader(side)
    guard=r.FrozenStudy('FG04')
    guard.begin_reader(ref)
    reader=r.FrozenReadout(side,ref)
    def read(w):
        out=[]
        for batch in w.split(64 if side=="lora" else 256):
            z,_,f,*_=reader(exact(batch))
            out.append(z)
        return torch.cat(out)
    def swap(t):
        return torch.cat(t.chunk(2)[::-1])
    history=[]
    records={k:[] for k in m.group(key)}
    rows=[]
    for scene,view in enumerate([*b.VIEWS[1:],"clean"]):
        if view!="clean":
            data=np.load(b.source_parent(side)/'R0'/(view+'.npy'),mmap_mode='r',allow_pickle=False)
            assert data.shape==(300,2 if side=='wisig' else 4,b.N[side])
        rng=torch.Generator(device='cuda').manual_seed(2026123690+scene)
        for j in range(0,300,16):
            sl=slice(j,j+16)
            if view=="clean":
                y=clean[sl]
                twin=y+.01*rms(y)*torch.randn(y.shape,dtype=y.dtype,device=y.device,generator=rng)
            else:
                y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
                twin=s+rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
            obs=torch.cat((y,twin))
            label=read(clean[sl]).argmax(1).repeat(2)
            a,waves,values=model.proposals(obs)
            assert torch.equal(waves[:,4],obs)
            whole=torch.cat((a[:,None],waves),1)
            logits=read(whole.flatten(0,1)).view(len(obs),6,-1)
            chosen=logits.argmax(-1)
            hit_all=chosen==label[:,None]
            initial,raw=hit_all[:,0],hit_all[:,5]
            available=hit_all[:,1:].any(1)&~initial
            hard=hit_all[:,1:].float()-initial[:,None].float()
            joint=swap(logits.softmax(-1).mean(1)).gather(1,chosen)
            other=joint[:,1:]-joint[:,:1]
            if view!="clean":
                history.append(torch.stack((values[:,:,0],values[:,:,1],values[:,:,2],hard,other),-1).cpu())
            grid=torch.arange(len(obs),device=obs.device)
            for i,k in enumerate(m.group(key)):
                act=m.select(k,values)
                hit=hit_all[grid,act]
                swapped=hit_all[grid,swap(act)]
                cols=dict(prior=initial,raw=raw,restored=hit,fix=hit&~initial,harm=initial&~hit,
                    raw_opportunity=~initial&raw,raw_saved=hit&~initial&raw,
                    sacrificed=initial&~raw&~hit,both_fix=hit&~initial&~raw,both_harm=~hit&initial&raw,
                    available=available,retained=available&hit,no_change=act==0,channel=act==1,
                    local=act==2,total=act==3,half=act==4,literal=act==5,
                    switch=act!=swap(act),swap_hit=swapped,won_swap=hit&~swapped,lost_swap=~hit&swapped,
                    change_sum=((whole[grid,act]-a)/rms(a)).abs().square().mean(1).sqrt(),
                    predicted_sum=torch.where(act==0,0.,values[grid,(act-1).clamp_min(0),0]),
                    calibrated_sum=torch.where(act==0,0.,values[grid,(act-1).clamp_min(0),1]))
                records[k].append(torch.stack(torch.stack(tuple(cols.values()),1).chunk(2)).cpu())
        for k in m.group(key):
            t=torch.cat(records[k],1)
            records[k]=[]
            assert t.shape==(2,300,len(cols)) and torch.isfinite(t).all()
            for draw,v in zip(("original","redraw"),t,strict=True):
                row=dict(part="held",side=side,key=k,scene=view,draw=draw,n=len(v))
                row.update({f:float(z0) if f.endswith('_sum') else int(z0) for f,z0 in zip(cols,v.double().sum(0),strict=True)})
                assert row['prior']+row['fix']-row['harm']==row['restored']
                assert row['retained']==row['fix']==row['raw_saved']+row['both_fix']
                assert row['harm']==row['sacrificed']+row['both_harm']
                rows.append(row)
    selected=r.ids_for(side)
    parts={4:[],5:[]}
    for index2 in range(r.SHARDS):
        bank=r.cache(side,index2,selected[index2])
        for block in (4,5):
            q=bank[block]
            scenes=q['ids'][:,3].view(-1,18)
            first=(scenes[:,:,None]==torch.arange(6)).long().argmax(1)
            slots=(first+18*torch.arange(len(scenes))[:,None]).flatten()
            assert torch.equal(q['ids'][slots,3],torch.arange(6).repeat(len(scenes)))
            labels=read(q['x'].cuda()).argmax(1)
            y,a=q['raw'][0]
            for draw in (0,1):
                for sl in slots.split(48 if side=="lora" else 192):
                    obs=y[draw,sl].cuda()
                    base=a[draw,sl].cuda()
                    waves,features=model.editor.observe(obs,base,model.protect)
                    logits=read(torch.cat((base[:,None],waves),1).flatten(0,1)).view(len(sl),6,-1)
                    hit=logits.argmax(2)==labels[(sl//18).cuda(),None]
                    h=hit[:,1:].float()-hit[:,:1].float()
                    selector=model.editor.selector
                    score=m.expected(selector(features))
                    raw,lower=selector.lookup(score)
                    parts[block].append(torch.stack((score,raw,lower,h),-1).cpu())
    for block,name in ((4,"fit"),(5,"calibration")):
        sample=torch.cat(parts[block])
        assert sample.shape==(14400 if block==4 else 7200,5,4)
        for arm,choice in enumerate(('channel','local','total','half','literal')):
            score,raw,lower,h=sample[:,arm].unbind(1)
            for rule,v in [('score',score),('cal',raw),('lower',lower)]:
                allowed=v>0
                rows.append(dict(part="study",side=side,key=key,cohort=name,branch=choice,rule=rule,
                         n=len(h),fix=int((h==1).sum()),harm=int((h==-1).sum()),auc=auc(v,h),
                         allowed=int(allowed.sum()),won=int((allowed&(h==1)).sum()),lost=int((allowed&(h==-1)).sum()),
                         predicted_positive=float(raw[allowed].sum()),net_positive=int(h[allowed].sum())))
    reader.close()
    guard.end_reader(ref)
    history=torch.cat(history)
    assert history.shape==(3600,5,5)
    for action,name in enumerate(('channel','local','total','half','literal')):
        score,cal,lower,h,other=history[:,action].unbind(1)
        for rule,value in [('score',score),('cal',cal),('lower',lower)]:
            active=value>0
            rows.append(dict(part="rank",side=side,key=key,branch=name,rule=rule,n=len(h),fix=int((h==1).sum()),
                harm=int((h==-1).sum()),auc=auc(value,h),twin_auc=auc(other,h),allowed=int(active.sum()),
                won=int((active&(h==1)).sum()),lost=int((active&(h==-1)).sum()),
                predicted_positive=float(cal[active].sum()),net_positive=int(h[active].sum())))
        cuts=model.editor.selector.cuts[action].cpu()
        bucket=(score[:,None]>cuts[None]).long().sum(1)
        for j in range(m.BINS):
            mask=bucket==j
            rate=float(model.editor.selector.utility[action,j])
            low=float(model.editor.selector.lower[action,j])
            rows.append(dict(part="bins",side=side,key=key,branch=name,bin=j,action=action+1,n=int(mask.sum()),
                rate=rate,lower=low,net=int(h[mask].sum()),fix=int((mask&(h==1)).sum()),
                harm=int((mask&(h==-1)).sum()),expect=float(mask.sum())*rate))
    print(json.dumps(rows,allow_nan=False))


if __name__=="__main__":
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
