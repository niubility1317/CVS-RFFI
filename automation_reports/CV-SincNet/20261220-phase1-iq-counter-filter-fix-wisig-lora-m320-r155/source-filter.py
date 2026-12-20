"""A proposal pair, verification pair and confirmation pair on R148 block 5. Frozen study only, no TX labels."""
import sys,json
import torch
import counter_filter_run as r
import counter_filter as m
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
    grouped=[[] for _ in range(6)]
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
        rng=torch.Generator(device='cuda').manual_seed(2026124561+j)
        for scene in range(6):
            slots=(scenes==scene).long().argmax(1)+torch.arange(75)*18
            assert torch.equal(pos,q['ids'][slots,0]) and (q['ids'][slots,3]==scene).all()
            y,a=[t[:,slots].cuda() for t in q['raw'][0]]
            s=q['s'][slots].cuda()
            qs=r.prior.readout(reader,project,side,q['q'][slots].cuda())[0]
            reliable=trust*(qs.argmax(1)==lab)
            sigma=(y-s[None]).abs().square().mean((0,2)).sqrt()
            quiet=q['q'][slots].cuda()
            targets=(8,9,10,11,12,13,14,15,16,17,18,19)
            def classify(v):
                logits=r.prior.readout(reader,project,side,v.flatten(0,1))[0]
                labels=lab.repeat(len(v))
                return (logits.argmax(1)==labels).view(len(v),-1),margin(logits,labels).view(len(v),-1)
            coeffs=[]
            basic=[]
            for obs,base in zip(y,a,strict=True):
                d,f=model.inputs(obs,base)
                ops=[model.heads[i].details(base,d,f) for i in range(20)]
                coeffs.append(torch.stack([ops[i][7] for i in targets]))
                hit,base_gap=classify(base[None])
                raw,_=classify(obs[None])
                restored,after=classify(torch.stack([base+t[0] for t in ops]))
                without,before=classify(torch.stack([base+t[0]-t[3] for t in ops]))
                alone,gap=classify(torch.stack([base+t[3] for t in ops]))
                proxy=hit.long()*2+raw.long()
                truth=r.tile_targets((obs,base,s,quiet,x))
                zeros=base.real.new_zeros((6,len(obs)))
                states=torch.stack([t[4] for t in ops[6:]])
                dmg=torch.stack([t[5] for t in ops[6:]])
                def pad(v):
                    return torch.cat((zeros,v))
                def total(v):
                    return v.double().sum(1)
                masks=dict(prior=hit.expand_as(restored),restored=restored,fix=~hit&restored,harm=hit&~restored,
                           prior_save=~hit&raw&restored,prior_loss=hit&~raw&~restored,
                           shared_fix=~hit&~raw&restored,shared_harm=hit&raw&~restored,
                           filter_gain=restored&~without,filter_loss=~restored&without,
                           synergy=restored&~without&~alone,conflict=~restored&(without|alone),
                           joint_margin=after-torch.maximum(before,gap),
                           baseline_delta=after-base_gap,adaptive_seen=pad(torch.ones_like(dmg[:,:,0,0])),
                           correct_state=pad(states.argmax(-1)==proxy),
                           brier=pad((states.softmax(-1)-torch.nn.functional.one_hot(proxy,4)).square().sum(-1)),
                           filter_size=torch.stack([r.energy(t[3]/m.rms(base)).sqrt() for t in ops]))
                for u,name in enumerate(('noise','response','real','imag')):
                    masks[name+'_mae']=pad((dmg[:,:,u]-truth[:,u]).abs().mean(-1))
                for l in range(4):
                    masks['support'+str(l)]=(proxy==l).expand_as(restored)
                    masks['identified'+str(l)]=pad((states.argmax(-1)==l)&(proxy==l))
                basic.append({k:total(v) for k,v in masks.items()})
            proposal=torch.stack(coeffs).mean(0)
            # Draw two new pairs with no shared noise with the proposal or with one another.
            tests=[]
            for j2 in range(4):
                obs=s+sigma[:,None]*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
                base=torch.cat([model.parent(p) for p in obs.split(36)])
                d,f=model.inputs(obs,base)
                goal=normalized_target(side,x,base)
                src=[]
                for i in targets:
                    op=model.heads[i].details(base,d,f)
                    src.append(base+op[0]-op[3])
                src=torch.stack(src)
                applied=torch.stack([src[h]+m.apply_taps(base,f[4],proposal[h],i<17) for h,i in enumerate(targets)])
                h0,z0=classify(src)
                h1,z1=classify(applied)
                e0=r.energy((src-goal)/m.rms(base))
                e1=r.energy((applied-goal)/m.rms(base))
                benefit=(e0-e1)/(e0+.002)
                delta=z1-z0
                ok=(reliable>.5)&(delta>.002)&(benefit>-.002)
                bad=((reliable>.5)&(delta<-.002))|((benefit<-.01)&(delta<=.002))
                tests.append((ok,bad,h1&~h0,~h1&h0,delta))
            ok,bad,won,lost,delta=[torch.stack(parts) for parts in zip(*tests,strict=True)]
            accepted=ok[:2].all(0)
            rejected=bad[:2].all(0)
            hold=dict(verified=accepted,rejected=rejected,replicated=accepted&ok[2:].all(0),
                      reversed=accepted&bad[2:].all(0),continued_bad=rejected&bad[2:].all(0),
                      confirm_fix=(accepted*won[2:]).sum(0),confirm_harm=(accepted*lost[2:]).sum(0),
                      reject_fix=(rejected*won[2:]).sum(0),reject_harm=(rejected*lost[2:]).sum(0),
                      any_fix=won[2:].sum(0),any_loss=lost[2:].sum(0),
                      confirm_gap=accepted*delta[2:].mean(0))
            vals={k:basic[0][k]+basic[1][k] for k in basic[0]}
            for k,v in hold.items():
                vals[k]=torch.cat((v.new_zeros(8,dtype=torch.float64),v.double().sum(1)))
            grouped[scene].append(torch.stack(tuple(vals.values()),1).cpu())
    assert torch.cat(all_ids).unique().numel()==600
    rows=[]
    for scene,parts in enumerate(grouped):
        agg=torch.stack(parts).sum(0)
        assert agg.isfinite().all()
        for i,stats in enumerate(agg):
            row=dict(side=side,key=m.group(lead)[i],code='ABCDEFGHIJKLMNOPQRST'[i],
                     scene=b.VIEWS[scene+1],n=1200,packets=600,**dict(zip(vals,stats.tolist(),strict=True)))
            assert row['restored']==row['prior']+row['fix']-row['harm']
            assert row['fix']==row['prior_save']+row['shared_fix']
            assert row['harm']==row['prior_loss']+row['shared_harm']
            assert row['verified']+row['rejected']<=600
            rows.append(row)
    reader.close()
    guard.end_reader(ref)
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
