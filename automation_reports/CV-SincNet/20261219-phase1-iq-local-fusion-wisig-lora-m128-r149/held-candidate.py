"""Source-only discrimination of corrections versus damage, fixed weights."""
import json,sys
import torch
import numpy as np
from fit import policy,load
import local_fusion_run as r
import local_fusion as m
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
            a=model.parent(obs)
            waves,features=model.editor.observe(obs,a)
            values=model.editor.values(features)
            mix,dirty,event=[m.expected(head(features)) for head in model.editor.heads]
            ranks=torch.stack((mix,mix,dirty,event),2)
            fixed=(a+waves[:,2])*.5
            fixed_hit=read(fixed).argmax(-1)==label
            deviation=((waves[:,3]-fixed)/rms(a)).abs().square().mean(1).sqrt()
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
                history.append(torch.cat((ranks,values,hard[:,:,None],other[:,:,None]),-1).cpu())
            grid=torch.arange(len(obs),device=obs.device)
            for i,k in enumerate(m.group(key)):
                act=m.select(k,values)
                hit=hit_all[grid,act]
                swapped=hit_all[grid,swap(act)]
                cols=dict(prior=initial,raw=raw,restored=hit,fix=hit&~initial,harm=initial&~hit,
                    raw_opportunity=~initial&raw,raw_saved=hit&~initial&raw,
                    sacrificed=initial&~raw&~hit,both_fix=hit&~initial&~raw,both_harm=~hit&initial&raw,
                    available=available,retained=available&hit,no_change=act==0,channel=act==1,
                    local=act==2,total=act==3,fused=act==4,literal=act==5,
                    switch=act!=swap(act),swap_hit=swapped,won_swap=hit&~swapped,lost_swap=~hit&swapped,
                    change_sum=((whole[grid,act]-a)/rms(a)).abs().square().mean(1).sqrt(),
                    fixed_hit=fixed_hit,fusion_hit=hit_all[:,4],mask_won=~fixed_hit&hit_all[:,4],
                    mask_lost=fixed_hit&~hit_all[:,4],deviation_sum=deviation,
                    mask_only=hit_all[:,4]&~hit_all[:,[0,1,2,3,5]].any(1),
                    kept_mask_only=hit&hit_all[:,4]&~hit_all[:,[0,1,2,3,5]].any(1),
                    selected_score_sum=torch.where(act==0,0.,values[grid,(act-1).clamp_min(0),max(0,i-4)]))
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
    reader.close()
    guard.end_reader(ref)
    history=torch.cat(history)
    assert history.shape==(3600,5,10)
    for action,name in enumerate(('channel','local','total','fused','literal')):
        h,other=history[:,action,-2:].unbind(1)
        for j,mode in enumerate('EFGH'):
            score,lower=history[:,action,j],history[:,action,4+j]
            table=(model.editor.heads[0],model.editor.split,*model.editor.heads[1:])[j]
            cuts=table.cuts[action].cpu()
            bucket=(score[:,None]>cuts[None]).long().sum(1)
            active=lower>0
            cal=table.utility[action].cpu()[bucket]
            torch.testing.assert_close(lower,table.lower[action].cpu()[bucket])
            rows.append(dict(part="rank",side=side,key=key,branch=name,mode=mode,n=len(h),
                fix=int((h==1).sum()),harm=int((h==-1).sum()),auc=auc(score,h),twin_auc=auc(other,h),
                allowed=int(active.sum()),won=int((active&(h==1)).sum()),lost=int((active&(h==-1)).sum()),
                predicted_positive=float(cal[active].sum()),net_positive=int(h[active].sum())))
            for k in range(m.BINS):
                mask=bucket==k
                rate=float(table.utility[action,k])
                low=float(table.lower[action,k])
                rows.append(dict(part="bins",side=side,key=key,branch=name,bin=k,action=action+1,
                    n=int(mask.sum()),mode=mode,rate=rate,lower=low,net=int(h[mask].sum()),
                    fix=int((mask&(h==1)).sum()),harm=int((mask&(h==-1)).sum()),expect=float(mask.sum())*rate))
    print(json.dumps(rows,allow_nan=False))


if __name__=="__main__":
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
