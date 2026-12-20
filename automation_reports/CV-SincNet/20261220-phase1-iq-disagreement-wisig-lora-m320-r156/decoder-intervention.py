"""Frozen source ablations of the explicit decoder inputs. Never used for test inference."""
import sys,json
import torch
import disagreement_run as r
import disagreement as m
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
            s=q['s'][slots].cuda()
            quiet=q['q'][slots].cuda()
            chosen=(2,3,5,7,9,10,11,12,14,17,19)
            for obs,base in zip(y,a,strict=True):
                d,f=model.inputs(obs,base)
                def logits(v):
                    return r.prior.readout(reader,project,side,v)[0]
                baseline=logits(base).argmax(1)==lab
                raw=logits(obs).argmax(1)==lab
                proxy=baseline.long()*2+raw.long()
                uncertain=(baseline!=raw)
                exact=r.tile_targets((obs,base,s,quiet,x)).tanh()
                hard=torch.nn.functional.one_hot(proxy,4).float()[:,:,None].expand_as(exact)
                masks=[]
                for ix in chosen:
                    head=model.heads[ix]
                    net=head.adaptive
                    inputs=[]
                    hook=net.decode.register_forward_pre_hook(lambda mod,inp:inputs.append(inp[0]))
                    try:
                        normal=head.details(base,d,f)
                    finally:
                        hook.remove()
                    z,=inputs
                    h,state,sim=z.split((128,4,4),dim=1)
                    reverse=state[:,[0,2,1,3]]
                    flip=torch.where(uncertain[:,None,None],reverse,state)
                    def decode(p,e):
                        return torch.cat((h,p,e),1)
                    candidates=torch.cat((z,decode(torch.full_like(state,.25),sim),decode(hard,sim),
                                         decode(flip,sim),decode(state,exact)))
                    dec=net.decode(candidates)
                    scale=1.+net.scale(dec).tanh()
                    mult=torch.nn.functional.interpolate(scale,size=base.shape[1],mode="linear",align_corners=False)[:,0]
                    original=head.original.details(base,d,f[:4])[0]
                    changes=mult*original.repeat(5,1)
                    if net.coeff is not None:
                        coeff=m.LIMIT*net.coeff(dec).tanh()
                        changes+=torch.cat([m.synthesize(base,f[4],v) for v in coeff.chunk(5)])
                    changes=changes.view(5,len(obs),-1)
                    torch.testing.assert_close(changes[0],normal[0],atol=.00002,rtol=.0005)
                    value=logits((base+changes).flatten(0,1))
                    ok=value.argmax(1).view(5,-1)==lab
                    gaps=margin(value,lab.repeat(5)).view(5,-1)
                    correct=ok[:1]
                    delta=gaps[1:]-gaps[:1]
                    size=(r.energy((changes[1:]-changes[:1])/m.rms(base))).sqrt()
                    changed=ok[1:]!=correct
                    gain=ok[1:]&~correct
                    loss=~ok[1:]&correct
                    groups=dict(correct=correct.expand_as(gain),win=gain,loss=loss,
                                moved=changed,size=size,absolute_gap=delta.abs(),gap=delta,
                                raw_total=((proxy==1)[None]).expand_as(gain),
                                prior_total=((proxy==2)[None]).expand_as(gain),
                                raw_gap=delta*(proxy==1),prior_gap=delta*(proxy==2),
                                raw_win=gain&(proxy==1),raw_loss=loss&(proxy==1),
                                prior_win=gain&(proxy==2),prior_loss=loss&(proxy==2),
                                head_size=r.energy(changes[:1]/m.rms(base)).sqrt().expand_as(gain))
                    masks.append(torch.stack([v.double().sum(1) for v in groups.values()],1))
                grouped[scene].append(torch.stack(masks).cpu())
    assert torch.cat(all_ids).unique().numel()==600
    reader.close()
    guard.end_reader(ref)
    rows=[]
    for scene,parts in enumerate(grouped):
        agg=torch.stack(parts).sum(0)
        assert agg.isfinite().all()
        for i,measure in zip(chosen,agg,strict=True):
            for intervention,stats in zip(("uniform","proxy","reverse","exact_local"),measure,strict=True):
                row=dict(side=side,key=m.group(lead)[i],code='ABCDEFGHIJKLMNOPQRST'[i],
                         scene=b.VIEWS[scene+1],n=1200,intervention=intervention,
                         **dict(zip(groups,stats.tolist(),strict=True)))
                assert row['moved']==row['win']+row['loss']
                rows.append(row)
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
