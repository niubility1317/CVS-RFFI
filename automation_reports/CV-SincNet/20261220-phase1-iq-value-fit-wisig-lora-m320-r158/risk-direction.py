"""Exploratory source-only decomposition of harm prediction on held packets and redraws."""
import sys,json
import torch
import value_fit_run as r
import value_fit as m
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
    for label,train,fresh in [('held_new',False,True)]:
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
                        net,risk,_,_,_=head.estimate(base,f,observations)
                        val=truth[...,0]-truth[...,1]
                        deployed=net if risk is None else net-.15*risk.sigmoid()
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
                                         ideal_hit[:,None].expand_as(val).float(),deployed,
                                         net.roll(1,0),torch.zeros_like(net) if risk is None else risk.sigmoid()),2)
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
            assert data.shape==(2,20,600 if scene<6 else 3600,3,10)
            assert data.isfinite().all()
            for h,idx in enumerate(range(20)):
                score,target,hit,anchor,policy_hit,greedy_hit,ideal_hit,deployed,shuffled,risk_prob=data[:,h].unbind(-1)
                n=score.numel()//3
                left,right=torch.triu_indices(3,3,offset=1)
                delta=target[:,:,left]-target[:,:,right]
                state=score[:,:,left]-score[:,:,right]
                deployed_diff=deployed[:,:,left]-deployed[:,:,right]
                shuffled_diff=shuffled[:,:,left]-shuffled[:,:,right]
                relevant=delta.abs()>.05
                flip=((target[0]>.05)&(target[1]<-.05))|((target[0]<-.05)&(target[1]>.05))
                agree=(score[0]-score[1])*(target[0]-target[1])
                hard=target.abs()>.05
                if not model.heads[idx].cfg['veto']:
                    continue
                harm=target<-.05
                benefit=target>.05
                flat=~hard
                risk=risk_prob
                # Within observation: choose the riskier of two different actions.
                unequal=harm[:,:,left]!=harm[:,:,right]
                decisive=(harm[:,:,left]&benefit[:,:,right])|(benefit[:,:,left]&harm[:,:,right])
                comparison=(risk[:,:,left]-risk[:,:,right])*(harm[:,:,left].float()-harm[:,:,right].float())
                contrast=(risk[0]-risk[1])*(target[1]-target[0])
                # Separate actual proxy decision breaks from margin-only changes.
                base_right=anchor>0
                broken=base_right&(hit==0)
                rescued=~base_right&(hit>0)
                row=dict(side=side,key=m.group(lead)[idx],code='ABCDEFGHIJKLMNOPQRST'[idx],
                         scene=b.VIEWS[scene+1] if scene<6 else 'six',n=target.numel(),
                         harm=int(harm.sum()),benefit=int(benefit.sum()),flat=int(flat.sum()),
                         harm_auc=auc(harm,risk),severity_auc=auc(hard,risk),
                         benefit_auc=auc(benefit,risk),direction_auc=auc(harm[hard],risk[hard]),
                         harmed_score=risk[harm].mean().item(),helped_score=risk[benefit].mean().item(),
                         flat_score=risk[flat].mean().item(),actions=int(unequal.sum()),
                         action_wins=wins(comparison[unequal]),explicit=int(decisive.sum()),
                         explicit_wins=wins(comparison[decisive]),flips=int(flip.sum()),
                         flip_wins=wins(contrast[flip]),breaks=int(broken.sum()),rescues=int(rescued.sum()),
                         break_auc=auc(broken[base_right],risk[base_right]),
                         rescue_auc=auc(rescued[~base_right],risk[~base_right]))
                assert row['n']==row['harm']+row['benefit']+row['flat']
                rows.append(row)
        all_results.extend(rows)
    reader.close()
    guard.end_reader(ref)
    print(json.dumps(all_results,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
