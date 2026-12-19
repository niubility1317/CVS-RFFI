"""Frozen source diagnostic. Same packets and channels, only the noise is redrawn."""
import json
import sys
import numpy as np
import torch
import dual_timescale_run as r
from dual_timescale import components,Recovery,config,select,prediction,ARMS,group
from margin_transfer import rms
from fit import policy,load
from predict import decide

b=r.b


def statistics(pred,truth,use):
    a=pred[use].double()
    if truth.ndim==2:
        truth=truth[None].expand_as(pred)
    b=truth[use].double()
    return [len(a),*[u.sum(0).tolist() for u in (a,b,a*a,b*b,a*b,(a-b).abs(),b.abs())]]

@torch.no_grad()
def run(side,index):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    readers={}
    for lead in ARMS[::4]:
        root=b.RUNS/r.RUN/side/lead
        meta=b.read(root/"frozen.json")
        assert all(meta[k]==v for k,v in r.metadata(side,lead).items())
        model=load(root/"final.pt",Recovery(lead,b.N[side])).eval().requires_grad_(False)
        if lead==ARMS[0]:
            physical=model.parent
        else:
            current=model.parent.state_dict()
            assert all(torch.equal(v,current[k]) for k,v in physical.state_dict().items())
        readers[lead]=model.risk.cuda()
    physical.cuda()
    model.parent=physical
    ref,exact,_=b.get_reader(side)
    watch=r.FrozenStudy("FG04")
    watch.begin_reader(ref)
    root=b.RUNS/r.stored.RUN/side
    cached=torch.load(str(root/f"shard{index}.pt"),map_location='cpu',mmap=True,weights_only=True)
    assert cached['meta']==r.stored.metadata(side,'RWR0') and cached['index']==index
    data=cached['data']
    left,right,single=r.stored.paired_indices(data[-1])
    ids=data[-1][left]
    assert ids.shape==(2700,4)
    order=(ids[:,0]*37+ids[:,2]).argsort()
    original=torch.cat((left[order],right[order]))
    feats,delta,_,target=data[:4]
    features=[feats[original].cuda(),delta[original].cuda(),r.stable.signed(target[original,:,0].long()).cuda()]
    teachers=r.teachers(side,torch.cat([r.replay.source(side,j)[1] for j in range(8)]))
    teachers=teachers.view(2,21600,6,4)[:,index*2700:(index+1)*2700][:,order].cuda()
    center=teachers[...,0]-teachers[...,1]
    true_mu=center.mean(0).repeat(2,1)
    mean_seq=teachers[...,3].mean(0).repeat(2,1)
    true_var=(teachers[...,2].mean(0)+center.var(0,unbiased=False)).repeat(2,1)
    reader=r.FrozenReadout(side,ref)
    rng=torch.Generator(device="cuda").manual_seed(2026123391+index)
    pool=[]
    replay=[]
    at=0
    for x,y,s,info in r.exposures(side,index):
        assert torch.equal(info.cpu(),data[-1][at:at+len(info)])
        at+=len(info)
        if int(info[0,2])>=18:
            continue
        clean=r.replay.teacher(reader,exact,x)
        sigma=rms(y-s)
        obs=[]
        for _ in range(2):
            z=s+sigma*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
            a,edits,c,d=model.observe(z)
            waves=torch.cat((a[:,None],edits),1)
            records=[r.replay.teacher(reader,exact,q) for q in waves.flatten(0,1).split(70)]
            logits,h,f=[torch.cat(v).unflatten(0,(len(z),7)) for v in zip(*records,strict=True)]
            truth=r.old.targets(logits,h,*clean[:2])
            dist=(1.-torch.nn.functional.cosine_similarity(f,clean[2][:,None],dim=-1)).clamp_min(0.).mean(2)
            obs.append((c,d,r.stable.signed(truth[:,:,0].long()),truth[:,:,2],r.replay.relative_gain(dist)[:,:,0]))
        pool.append([torch.stack(t,0) for t in zip(*obs,strict=True)])
        replay.append(info)
    assert at==5550
    observed=torch.cat(replay)
    perm=(observed[:,0]*37+observed[:,2]).argsort()
    assert torch.equal(ids[order],observed[perm].cpu())
    fresh=[torch.cat(t,1)[:,perm].flatten(0,1) for t in zip(*pool,strict=True)]
    obs_conf,obs_feature=fresh[3:]
    fresh=fresh[:3]
    reader.close()
    watch.end_reader(ref)
    rows=[]
    for name,(x,d,outcome) in [('original',features),('fresh',fresh)]:
        tx=torch.cat((outcome.new_zeros(len(x),1),outcome),dim=1)
        a0,a1=outcome.chunk(2)
        flip=(a0*a1<0)[None]
        i,j=torch.triu_indices(7,7,offset=1,device=x.device)
        strength=tx[:,i]-tx[:,j]
        held=torch.arange(5,device=x.device)[:,None]==ids[order,1].cuda()[None].repeat(1,2)
        for lead,net in readers.items():
            cfg=config(lead)
            raw=[]
            parts=[]
            for sl in range(0,len(x),256):
                out=net(x[sl:sl+256],d[sl:sl+256])
                raw.append(prediction(out,cfg))
                parts.append(components(out,cfg))
            summary=torch.cat(raw,1)
            assert torch.isfinite(summary).all()
            score,mu,offset,var,seq,weight=[torch.cat(g,1) for g in zip(*parts,strict=True)]
            compare=torch.cat((torch.zeros_like(score[:,:,:1]),score),2)
            correct=(compare[:,:,i]-compare[:,:,j])*strength[None]>0
            gap=(score[:,:2700]-score[:,2700:])*a0[None]
            cand=torch.arange(len(x),device=x.device)
            policy={}
            if name=="fresh":
                netgain=score-.25*summary[...,1]
                avg=netgain.mean(0)
                opportunities=summary[:,:,0,2]-summary[:,:,0,3]
                lower=avg-netgain.std(0,unbiased=False)
                for step,value in [('mean',score.mean(0)),('charged',avg),('lower',lower),
                                   ('safe',lower.masked_fill((opportunities.mean(0)<=0)[:,None],-torch.inf)),
                                   ('strict',lower.masked_fill((netgain<=0).any(0)|((opportunities<=0).any(0))[:,None],-torch.inf))]:
                    best,which=value.max(1)
                    take=best>0
                    if step=='strict':
                        assert torch.equal(torch.where(take,which+1,0),select(group(lead)[3],summary))
                    v=outcome[cand,which]
                    policy[step]=[int(take.sum()),int((take&(v>0)).sum()),int((take&(v<0)).sum())]
            for relation,use in [('excluded',held),('in_training',~held)]:
                signals={}
                if name=='fresh':
                    if cfg['stable']:
                        signals['stable']=statistics(mu,true_mu,use)
                        signals['variance']=statistics(var,true_var,use)
                    if cfg['instant']:
                        true_change=obs_conf-true_mu if cfg['center'] else obs_conf
                        signals['innovation' if cfg['center'] else 'instant']=statistics(offset,true_change,use)
                    if cfg['sequence']:
                        true_seq=obs_feature-mean_seq if cfg['center'] else obs_feature
                        signals['sequence_change' if cfg['center'] else 'sequence']=statistics(
                             seq*(2. if cfg['center'] else 1.),true_seq,use)
                    signals['combined']=statistics(score,obs_conf,use)
                    signals['twin_delta']=statistics(score[:,:2700]-score[:,2700:],
                                         obs_conf[:2700]-obs_conf[2700:],use[:,:2700])
                mask=use[:,:2700,None]&flip
                contested=use[:,:,None]&(strength!=0)[None]&(i>0)
                against=use[:,:,None]&(strength!=0)[None]&(i==0)
                def n(t):
                    return int(t.sum())
                rows.append(dict(side=side,shard=index,group=lead,noise=name,heads=relation,
                  signals=signals,policy=policy if relation=='excluded' else {},pairs=2700,flips=n(mask),flip_correct=n(mask&(gap>0)),
                  decisions=n(contested),correct=n(contested&correct),
                  keep_decisions=n(against),keep_correct=n(against&correct),
                  fix_events=n(outcome==1),harm_events=n(outcome==-1)))
    print(json.dumps(rows,allow_nan=False))


if __name__=="__main__":
    policy()
    run(sys.argv[1],int(sys.argv[2]))
