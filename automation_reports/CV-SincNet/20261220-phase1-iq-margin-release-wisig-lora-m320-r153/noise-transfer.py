"""Four independent draws on R148 block 5. Frozen study only, no TX labels."""
import sys,json
import torch
import margin_release_run as r
import margin_release as m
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
    selected=(8,9,10,11,16,17,18,19)
    all_ids=[]
    for j in range(8):
        q=r.cache(side,j,ids[j])[5]
        pos=q['ids'][::18,0]
        assert len(pos)==75
        all_ids.append(pos)
        x=q['x'].cuda()
        clean,_,cf=r.prior.readout(reader,project,side,x)
        lab=clean.argmax(1)
        scene_ids=q['ids'][:,3].view(-1,18)
        rng=torch.Generator(device='cuda').manual_seed(2026124511+j)
        for scene in range(6):
            slot=(scene_ids==scene).long().argmax(1)+torch.arange(75)*18
            assert torch.equal(pos,q['ids'][slot,0]) and (q['ids'][slot,3]==scene).all()
            y,a=[t[:,slot].cuda() for t in q['raw'][0]]
            s=q['s'][slot].cuda()
            quiet=q['q'][slot].cuda()
            clean2,_,sf=r.prior.readout(reader,project,side,quiet)
            reliable=clean2.argmax(1)==lab
            sigma=(y-s[None]).abs().square().mean((0,2)).sqrt()
            extra=s[None]+sigma[None,:,None]*torch.randn(y.shape,device=s.device,dtype=s.dtype,generator=rng)
            z=torch.cat([model.parent(p) for p in extra.flatten(0,1).split(36)]).view_as(extra)
            output=[]
            for obs,base in zip(torch.cat([y,extra]),torch.cat([a,z]),strict=True):
                d,features=model.inputs(obs,base)
                prior,h,bf=r.prior.readout(reader,project,side,base)
                orig=margin(prior,lab)
                good=prior.argmax(1)==lab
                teach=torch.minimum(r.prior.changed_margins(reader,h,bf,cf,lab),
                                    r.prior.changed_margins(reader,h,bf,sf,lab))-orig[:,None]
                records=[]
                for i in selected:
                    delta,_,_=model.heads[i](base,d,features)
                    logits,_,ff=r.prior.readout(reader,project,side,base+delta)
                    now=margin(logits,lab)
                    impact=r.prior.changed_margins(reader,h,bf,ff,lab)-orig[:,None]
                    keep,recover=r.conditions(i,orig,now,good,reliable.float())
                    protect=(impact<-.01).any(1)&(keep>0)
                    rescue=((impact<teach.clamp(0.,.4))&(teach>0)).any(1)&(recover>0)
                    unrestricted=((impact<-.01).any(1)&good&reliable)
                    if i==16:
                        protect.zero_()
                        rescue.zero_()
                    records.append(torch.stack((orig,now,good,logits.argmax(1)==lab,protect,rescue,unrestricted),1))
                output.append(torch.stack(records,1))
            # Four draws by packet by method. The two opposite draws supply the
            # shared improvement estimate. Do not pool any predictions for inference.
            orig,now,good,hit,protect,rescue,unrestricted=torch.stack(output).unbind(-1)
            good,hit=good.bool(),hit.bool()
            change=now-orig
            pair_min=change.view(2,2,75,len(selected)).amin(1)
            other=pair_min.flip(0).repeat_interleave(2,0)
            trusted=reliable[None,:,None].expand_as(good)
            support=trusted&(other>0)
            active=support&(now<.5)
            fix=hit&~good
            harm=good&~hit
            masks=dict(prior=good,correct=hit,fix=fix,harm=harm,original_fix=fix[:2],original_harm=harm[:2],
                       new_fix=fix[2:],new_harm=harm[2:],trusted=trusted,support=support,
                       positive=trusted&(change>0),supported_positive=support&(change>0),
                       active=active,active_loss=active&(change<other.clamp_max(.5)),
                       protect=protect,rescue=rescue,unrestricted=unrestricted,
                       incorrect_all=~hit.any(0),correct_all=hit.all(0),prior_all=good.all(0),
                       packet_up=hit.sum(0)>good.sum(0),packet_down=hit.sum(0)<good.sum(0),
                       fixed_multiple=fix.sum(0)>=2,harmed_multiple=harm.sum(0)>=2,
                       all_fixed=(~good.any(0))&hit.all(0),all_broken=good.all(0)&~hit.any(0),
                       changed=change,spread=change.std(0,unbiased=False))
            totals=torch.stack([v.reshape(-1,len(selected)).double().sum(0) for v in masks.values()],1).cpu()
            assert totals.isfinite().all()
            grouped[scene].append(totals)
    assert torch.cat(all_ids).unique().numel()==600
    rows=[]
    for scene,shards in enumerate(grouped):
        values=torch.stack(shards).sum(0)
        for idx,stats in zip(selected,values,strict=True):
            row=dict(side=side,key=m.group(lead)[idx],code='ABCDEFGHIJKLMNOPQRST'[idx],
                     scene=b.VIEWS[scene+1],n=2400,packets=600,**dict(zip(masks,stats.tolist(),strict=True)))
            assert row['correct']==row['prior']+row['fix']-row['harm']
            assert row['original_fix']+row['new_fix']==row['fix']
            assert row['original_harm']+row['new_harm']==row['harm']
            assert row['protect']<=row['unrestricted'] and row['supported_positive']<=row['support']
            rows.append(row)
    reader.close()
    guard.end_reader(ref)
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
