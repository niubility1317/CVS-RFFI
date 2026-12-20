"""After-freeze source audit. Evaluate only events which change a hard proxy decision."""
import sys,json
import torch
import event_direction_run as r
import event_direction as m
from fit import policy,load
from complex_wave_run import normalized_target
from fingerprint_preserve import margin
b=r.b


@torch.no_grad()
def probe(side,g):
    if side=='wisig':
        import rx_run
        rx_run.bind()
    lead=m.ARMS[g*20]
    path=b.RUNS/r.RUN/side/lead
    actual=b.read(path/'frozen.json')
    assert all(actual[k]==v for k,v in r.metadata(side,lead).items())
    model=load(path/'final.pt',m.Recovery(lead,b.N[side])).cuda().eval().requires_grad_(False)
    ref,_,project=b.get_reader(side)
    guard=r.FrozenStudy('FG04')
    guard.begin_reader(ref)
    reader=r.FrozenReadout(side,ref)
    ids=r.ids_for(side)
    all_results=[]
    for label,train,fresh in [('held_cached',False,False),('held_new',False,True)]:
        grouped=[[] for _ in range(6)]
        all_ids=[]
        for j in (range(1,8,2) if train else range(8)):
            q=r.cache(side,j,ids[j])[4 if train else 5]
            pos=q['ids'][::18,0]
            assert len(pos)==(150 if train else 75)
            all_ids.append(pos)
            x=q['x'].cuda()
            cl=r.prior.readout(reader,project,side,x)[0]
            trust,lab=cl.softmax(1).max(1)
            scenes=q['ids'][:,3].view(-1,18)
            for scene in range(6):
                slots=(scenes==scene).long().argmax(1)+torch.arange(len(pos))*18
                assert torch.equal(pos,q['ids'][slots,0]) and (q['ids'][slots,3]==scene).all()
                y,a=[t[:,slots].cuda() for t in q['raw'][0]]
                if fresh:
                    noiseless=q['s'][slots].cuda()
                    sigma=(y-noiseless[None]).abs().square().mean((0,2)).sqrt()
                    rng=torch.Generator(device='cuda').manual_seed(2026125153+100*int(train)+j*8+scene)
                    y=noiseless[None]+sigma[None,:,None]*torch.randn(y.shape,dtype=y.dtype,device=y.device,generator=rng)
                    a=torch.cat([model.parent(p) for p in y.flatten(0,1).split(36)]).view_as(y)
                paired=[]
                for obs,base in zip(y,a,strict=True):
                    d,f=model.inputs(obs,base)
                    shared,observations=model.observe(base,d,f)
                    def classify(w):
                        z=r.prior.readout(reader,project,side,w)[0]
                        return z.argmax(1)==lab,margin(z,lab)
                    good,before=classify(base)
                    raw,_=classify(obs)
                    def actual(parts):
                        p,v=parts
                        z=r.prior.readout(reader,project,side,torch.cat((base+p,base+v,base+p+v)))[0]
                        hit=(z.argmax(1)==lab.repeat(3)).float().view(3,-1).T
                        gaps=margin(z,lab.repeat(3)).view(3,-1).T-before[:,None]
                        val=.7*(gaps/.12).tanh()+.3*(hit-good.float()[:,None])
                        return torch.stack((val.relu(),(-val).relu()),-1),hit.bool()
                    shared_target=actual(shared)
                    results=[]
                    for i,head in enumerate(model.heads):
                        truth,hit=shared_target
                        net,state,active,sign,events,_,_=head.estimate(base,f,observations)
                        val=truth[...,0]-truth[...,1]
                        zeros=torch.zeros_like(val)
                        base_p=zeros if state is None else state.sigmoid().expand_as(val)
                        activity=zeros if active is None else active.sigmoid()
                        rescue=zeros if events is None else events[:,:,0].sigmoid()
                        damage=zeros if events is None else events[:,:,1].sigmoid()
                        forced=m.combine(head.cfg,good.float()[:,None],activity,
                                         None if sign is None else sign.tanh(),
                                         None if events is None else events.sigmoid())
                        deployed=net
                        weights=m.correction(observations[1],deployed)
                        extended=torch.nn.functional.pad(deployed,(1,0))
                        w=torch.cat((good[:,None],hit),1)
                        actual_score=torch.nn.functional.pad(val,(1,0))
                        def chosen(index):
                            return w.gather(1,index[:,None]).flatten()
                        policy_hit=chosen(weights.argmax(1))
                        greedy_hit=chosen(extended.argmax(1))
                        ideal_hit=chosen(actual_score.argmax(1))
                        # Group by packet and candidate. Contrasts across draws
                        # are matched on both the clean source and channel.
                        row=torch.stack((net,val,hit.float(),good[:,None].expand_as(val).float(),
                                         policy_hit[:,None].expand_as(val).float(),
                                         greedy_hit[:,None].expand_as(val).float(),
                                         ideal_hit[:,None].expand_as(val).float(),forced,
                                         net.roll(1,0),base_p,activity,rescue,damage,
                                         observations[1][:,1:],weights[:,1:],
                                         m.correction(observations[1],forced)[:,1:],
                                         m.correction(observations[1],net.roll(1,0))[:,1:],
                                         m.correction(observations[1],val)[:,1:]),2)
                        results.append(row)
                    paired.append(torch.stack(results).cpu())
                grouped[scene].append(torch.stack(paired))
        assert torch.cat(all_ids).unique().numel()==600
        def wins(tie):
            return float((tie>0).double().sum()+.5*(tie==0).double().sum())
        def cor(a,b):
            a,b=a.flatten().double(),b.flatten().double()
            x,y=a-a.mean(),b-b.mean()
            den=x.norm()*y.norm()
            return float(x@y/den) if den>0 else None
        def auc(y,v):
            plus=v[y].flatten()
            minus=v[~y].flatten().sort().values
            if not len(plus) or not len(minus):return None
            return float((torch.searchsorted(minus,plus)+torch.searchsorted(minus,plus,right=True)).double().mean()/(2*len(minus)))
        rows=[]
        for scene,blocks in enumerate([*grouped,sum(grouped,[])]):
            data=torch.cat(blocks,2)
            assert data.shape==(2,20,600 if scene<6 else 3600,3,18)
            assert data.isfinite().all()
            for h,idx in enumerate(range(20)):
                (score,target,hit,anchor,policy_hit,greedy_hit,ideal_hit,forced,shuffled,
                 base_p,activity,rescue,damage,prior,policy_w,forced_w,perm,proxy)=data[:,h].unbind(-1)
                cfg=model.heads[idx].cfg
                def mean(x):
                    return float(x.double().mean()) if x.numel() else None
                b0=anchor[:,:,0].bool()
                changed=(hit!=anchor)
                key=changed.any(2)
                rescue_set=key&~b0
                risk_set=key&b0
                harm=changed&(anchor>0)
                saved=changed&(anchor==0)
                state=base_p[:,:,0]
                val=hit-anchor
                row=dict(partition=label,side=side,key=m.group(lead)[idx],code='ABCDEFGHIJKLMNOPQRST'[idx],
                         scene=b.VIEWS[scene+1] if scene<6 else 'six',n=b0.numel(),critical=int(key.sum()),
                         can_save=int(rescue_set.sum()),can_harm=int(risk_set.sum()),flips=int(changed.sum()),
                         state_all=auc(b0,state) if cfg['conditional'] else None,
                         state_critical=auc(b0[key],state[key]) if cfg['conditional'] else None,
                         state_fix=mean(state[rescue_set]) if cfg['conditional'] else None,
                         state_harm=mean(state[risk_set]) if cfg['conditional'] else None,
                         missed_as_hit=int((rescue_set&(state>.5)).sum()) if cfg['conditional'] else None,
                         guard_as_hit=int((risk_set&(state>.5)).sum()) if cfg['conditional'] else None,
                         direction_auc=auc(saved[changed],score[changed]),
                         event_auc=auc(saved[changed],((1-base_p)*rescue-base_p*damage)[changed]) if cfg['transitions'] else None,
                         rescue_up=wins(score[saved]),damage_down=wins(-score[harm]),
                         saves=int(saved.sum()),harms=int(harm.sum()),
                         rescue_mean=mean(score[saved]),damage_mean=mean(score[harm]))
                # Expected correct count for a stochastic single-action draw.
                # The real deployed waveform uses a continuous mixture.
                for name,weights in [('prior',prior),('policy',policy_w),('forced',forced_w),
                                     ('permuted',perm),('proxy',proxy)]:
                    row[name+'_save']=float(weights[saved].double().sum())
                    row[name+'_harm']=float(weights[harm].double().sum())
                    row[name+'_net']=float((weights*val).double().sum())
                    assert abs(row[name+'_save']-row[name+'_harm']-row[name+'_net'])<1.e-5
                assert row['flips']==row['saves']+row['harms']
                rows.append(row)
        all_results.extend(rows)
    reader.close()
    guard.end_reader(ref)
    print(json.dumps(all_results,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
