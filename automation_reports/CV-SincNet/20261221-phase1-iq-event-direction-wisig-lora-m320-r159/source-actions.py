"""Single-IQ candidate control interventions on held source, with the original heads frozen."""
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
        for scene in range(6):
            slots=(scenes==scene).long().argmax(1)+torch.arange(75)*18
            assert torch.equal(pos,q['ids'][slots,0]) and (q['ids'][slots,3]==scene).all()
            y,a=[t[:,slots].cuda() for t in q['raw'][0]]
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
                stats=[]
                for i,head in enumerate(model.heads):
                    target,endpoints=shared_target
                    predicted,state,active,sign,events,_,delta=head.estimate(base,f,observations)
                    signed=target[...,0]-target[...,1]
                    prior=observations[1]
                    def force(t):
                        score=m.combine(head.cfg,good.float()[:,None],
                                        None if active is None else active.sigmoid(),
                                        None if sign is None else sign.tanh(),t)
                        return m.correction(prior,score)
                    w=m.correction(prior,predicted)
                    # Actual events are meaningful only in the known anchor stratum.
                    forced_events=torch.stack((endpoints&~good[:,None],~endpoints&good[:,None]),2).float()
                    options=dict(normal=w,no_value=prior,actual_value=m.correction(prior,signed),
                                 state_only=force(None if events is None else events.sigmoid()),
                                 state_events=force(forced_events),
                                 no_delta=w,permute=m.correction(prior,predicted.roll(1,0)),inherited=prior)
                    nw=torch.stack(list(options.values()))
                    changes=torch.stack([m.old.mix(shared,choice)+(0. if key in ('inherited','no_delta') else delta)
                                         for key,choice in options.items()])
                    z=r.prior.readout(reader,project,side,(base+changes).flatten(0,1))[0]
                    hit=z.argmax(1).view(len(options),-1)==lab
                    gap=margin(z,lab.repeat(len(options))).view_as(hit)
                    current=hit[:1]
                    def spread(t):
                        return t.expand_as(hit)
                    signed=target[...,0]-target[...,1]
                    worst=(~good&endpoints.any(1))
                    sd=(nw-w).abs().sum(2)*.5
                    masks=dict(prior=spread(good),correct=hit,fix=hit&~good,harm=~hit&good,
                               won=hit&~current,lost=~hit&current,changed=hit!=current,
                               raw_only=spread(~good&raw),base_only=spread(good&~raw),
                               raw_net=(hit.float()-current.float())*(~good&raw),
                               base_net=(hit.float()-current.float())*(good&~raw),
                               raw_save=hit&~good&raw,base_lost=~hit&good&~raw,
                               potential=spread(worst),captured=hit&worst,
                               outside=hit&~good&~worst,base_margin=gap-before,
                               shift=gap-gap[:1],absolute=(gap-gap[:1]).abs(),distance=sd,
                               size=r.prev.energy(changes/m.old.rms(base)).sqrt(),
                               move=r.prev.energy((changes-changes[:1])/m.old.rms(base)).sqrt(),
                               beneficial=spread((signed>.05).sum(1)),harmful=spread((signed<-.05).sum(1)),
                               value_up=spread(((signed>.05)&(predicted>0)).sum(1)),
                               value_down=spread(((signed<-.05)&(predicted<0)).sum(1)),
                               true_sum=spread(signed.sum(1)),pred_sum=spread(predicted.sum(1)),
                               true_sq=spread(signed.square().sum(1)),pred_sq=spread(predicted.square().sum(1)),
                               product=spread((signed*predicted).sum(1)),mae=spread((signed-predicted).abs().sum(1)),
                               hold=nw[:,:,0],physical=nw[:,:,1],detail=nw[:,:,2],joint=nw[:,:,3])
                    stats.append(torch.stack([v.double().sum(1) for v in masks.values()],1))
                grouped[scene].append(torch.stack(stats).cpu())
    assert torch.cat(all_ids).unique().numel()==600
    reader.close()
    guard.end_reader(ref)
    rows=[]
    for scene,parts in enumerate(grouped):
        agg=torch.stack(parts).sum(0)
        assert agg.isfinite().all()
        for i,measure in enumerate(agg):
            for kind,stats in zip(options,measure,strict=True):
                row=dict(side=side,key=m.group(lead)[i],code='ABCDEFGHIJKLMNOPQRST'[i],
                         scene=b.VIEWS[scene+1],n=1200,intervention=kind,
                         **dict(zip(masks,stats.tolist(),strict=True)))
                assert row['correct']==row['prior']+row['fix']-row['harm']
                assert row['changed']==row['won']+row['lost']
                assert row['fix']==row['captured']+row['outside']
                assert abs(sum(row[z] for z in ('hold','physical','detail','joint'))-1200)<.001
                if kind=='normal':assert row['move']==row['changed']==0
                rows.append(row)
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
