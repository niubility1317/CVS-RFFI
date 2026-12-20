"""Four independent draws on R148 block 5. Frozen study only, no TX labels."""
import sys,json
import torch
import balanced_modes_run as r
import balanced_modes as m
from fit import policy,load
from detail_residual import rms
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
    grouped=[[] for _ in range(6)]
    chosen=(13,14,15,17,18,19)
    all_ids=[]
    for j in range(8):
        q=r.cache(side,j,ids[j])[5]
        pos=q['ids'][::18,0]
        assert len(pos)==75
        all_ids.append(pos)
        x=q['x'].cuda()
        cl=r.prior.readout(reader,project,side,x)[0]
        trust,lab=cl.softmax(1).max(1)
        scenes=q['ids'][:,3].view(-1,18)
        rng=torch.Generator(device='cuda').manual_seed(2026124511+j)
        for scene in range(6):
            slots=(scenes==scene).long().argmax(1)+torch.arange(75)*18
            assert torch.equal(pos,q['ids'][slots,0]) and (q['ids'][slots,3]==scene).all()
            y,a=[t[:,slots].cuda() for t in q['raw'][0]]
            s=q['s'][slots].cuda()
            qs=r.prior.readout(reader,project,side,q['q'][slots].cuda())[0]
            reliable=trust*(qs.argmax(1)==lab)
            sigma=(y-s[None]).abs().square().mean((0,2)).sqrt()
            e=s[None]+sigma[None,:,None]*torch.randn(y.shape,device=s.device,dtype=s.dtype,generator=rng)
            anchor=torch.cat([model.parent(p) for p in e.flatten(0,1).split(36)]).view_as(e)
            observations=torch.cat((y,e))
            anchors=torch.cat((a,anchor))
            coeff=[]
            without=[]
            scores=[]
            for obs,base in zip(observations,anchors,strict=True):
                d,features=model.inputs(obs,base)
                ops=[model.heads[i].details(base,d,features) for i in chosen]
                coeff.append(torch.stack([op[3] for op in ops]))
                without.append(torch.stack([base+op[0]-op[4] for op in ops]))
                scores.append(r.prior.readout(reader,project,side,base)[0])
            # Average a pair of actions. Reuse this *same* action on both
            # independent recipient draws. No candidate is selected at inference.
            coeff=torch.stack(coeff)
            no=torch.stack(without)
            other=coeff.view(2,2,len(chosen),75,4).mean(1).flip(0).repeat_interleave(2,0)
            label=lab[None,None,:].expand(4,len(chosen),75)
            pz=torch.stack(scores)[:,None].expand(-1,len(chosen),-1,-1)
            hit=pz.argmax(3)==label
            yhat=[]
            transferred=[]
            benefits=[]
            for v,base in enumerate(anchors):
                basis=m.mode_basis(base)
                own=no[v]+(basis[None]*coeff[v,:,:,:,None]).sum(2)
                alternative=no[v]+(basis[None]*other[v,:,:,:,None]).sum(2)
                yhat.append(own)
                transferred.append(alternative)
                aligned=r.normalized_target(side,x,base)
                def error(z):
                    return r.energy((z-aligned[None])/rms(base)[None])
                base_error=error(no[v])
                benefits.append((base_error-error(alternative))/(base_error+.002))
            def inspect(z):
                value=r.prior.readout(reader,project,side,z.flatten(0,2))[0]
                return value.argmax(1).view_as(label)==label,margin(value,label.flatten()).view_as(label)
            h0,m0=inspect(no)
            h1,m1=inspect(torch.stack(yhat))
            h2,m2=inspect(torch.stack(transferred))
            _,_,ok,bad=r.verify_effect(other.reshape(-1,4),(m2-m0).flatten(),
                torch.stack(benefits).flatten(),reliable[None,None,:].expand_as(label).flatten())
            accepted=ok.view_as(hit).bool()
            rejected=bad.view_as(hit).bool()
            def partner(t):
                return t[[1,0,3,2]]
            won=h2&~h0
            lost=h0&~h2
            assert not (accepted&rejected).any()
            masks=dict(prior=hit,restored=h1,fix=h1&~hit,harm=hit&~h1,
                       action_win=h1&~h0,action_loss=h0&~h1,other_win=won,other_loss=lost,
                       accepted=accepted,rejected=rejected,repeat_ok=accepted&partner(accepted),
                       reverse=accepted&partner(rejected),repeat_bad=rejected&partner(rejected),
                       win_here=accepted&won,loss_here=accepted&lost,
                       win_next=accepted&partner(won),loss_next=accepted&partner(lost),
                       win_bad=rejected&partner(won),loss_bad=rejected&partner(lost),
                       supported=accepted&partner(m2>m0),unsupported=rejected&partner(m2<m0),
                       current_advantage=m2-m0,future_advantage=accepted*partner(m2-m0),
                       own_advantage=m1-m0,shared=accepted&partner(h2),
                       packet_up=h1.sum(0)>hit.sum(0),packet_down=h1.sum(0)<hit.sum(0),
                       repeat_fix=(h1&~hit).sum(0)>=2,repeat_harm=(hit&~h1).sum(0)>=2)
            def total(v):
                return v.double().sum((0,2)) if v.ndim==3 else v.double().sum(1)
            totals=torch.stack([total(v) for v in masks.values()],1).cpu()
            assert totals.isfinite().all()
            grouped[scene].append(totals)
    assert torch.cat(all_ids).unique().numel()==600
    rows=[]
    for scene,shards in enumerate(grouped):
        for idx,stats in zip(chosen,torch.stack(shards).sum(0),strict=True):
            row=dict(side=side,key=m.group(lead)[idx],code='ABCDEFGHIJKLMNOPQRST'[idx],
                     scene=b.VIEWS[scene+1],n=2400,packets=600,**dict(zip(masks,stats.tolist(),strict=True)))
            assert row['restored']==row['prior']+row['fix']-row['harm']
            assert row['accepted']+row['rejected']<=row['n']
            assert row['repeat_ok']+row['reverse']<=row['accepted']
            rows.append(row)
    reader.close()
    guard.end_reader(ref)
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
