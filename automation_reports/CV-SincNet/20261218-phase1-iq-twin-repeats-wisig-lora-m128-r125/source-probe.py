"""Single-held-receiver replay using the frozen measured bank. No query or TX truth."""
import json,sys,os
os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.path.insert(0,sys.argv[1])
import torch
import twin_repeats_run as run
m=run.base.m
torch.set_num_threads(2)
torch.set_grad_enabled(False)
rows=[]
for side in ('lora','wisig'):
    if side=='wisig':
        import rx_run
        rx_run.bind()
    data,counts=run.base.bank(side)
    x,obs,info,stable,ref,classes,pred=data
    ids,rx,code,scene=info.unbind(1)
    n=len(x)
    i=torch.arange(n)
    hit=obs[:,:,0].bool()
    reference=hit[i,ref]
    delta=hit.float()-reference.float()[:,None]
    order=run.base.order(info,torch.Generator().manual_seed(333))
    left=order[:,:72].flatten()
    right=order[:,72:144].flatten()
    assert torch.equal(info[left]+torch.tensor([0,0,18,0]),info[right])
    mate=i.clone()
    mate[left]=right
    mate[right]=left
    common=.5*(delta+delta[mate])
    diff=delta-common
    extra=~hit[:,:31].any(1)&hit[:,31:].any(1)
    before=hit[:,:31].any(1)
    after=hit.any(1)
    separate=after.long()+after[mate].long()
    both=(hit.long()+hit[mate].long()).amax(1)
    assert (separate>=both).all()
    for lead in run.ARMS[::8]:
        path=run.b.RUNS/run.RUN/side/lead
        meta=run.b.read(path/"frozen.json")
        assert all(meta[k]==v for k,v in run.metadata(side,lead).items())
        q=torch.load(str(path/'final.pt'),map_location='cpu',mmap=True,weights_only=True)
        net=m.TwinSurface().eval()
        net.load_state_dict({k[5:]:v for k,v in q.items() if k.startswith('head.')},strict=True)
        held=[]
        for j in range(0,n,256):
            sl=slice(j,j+256)
            out=m.utilities(net(x[sl]),ref[sl])
            held.append(out[rx[sl],torch.arange(len(out[0]))])
        all_scores=torch.cat(held)
        assert all_scores.isfinite().all()
        base,c,d=all_scores.unbind(-1)
        fields=dict(n=torch.ones(n),reference=reference,old_possible=before,possible=after,
                    extra=extra,shared_mse=(c-common).square().mean(1),
                    shared_zero=common.square().mean(1),diff_mse=(d-diff).square().mean(1),
                    diff_zero=diff.square().mean(1),diff_count=(diff!=0).sum(1),
                    diff_correct=(d*diff>0).sum(1),
                    base_mse=(base-delta).square().mean(1),adapted_mse=(c+d-delta).square().mean(1),
                    abs_zero=delta.square().mean(1))
        for key in run.group(lead):
            rule=m.config(run.mapping(key)[1])['rule']
            choice=m.select(all_scores[None],ref,rule)
            own=hit[i,choice]
            swapped=hit[i,choice[mate]]
            achieved=own.long()+own[mate].long()
            outcome=dict(**fields,correct=own,fix=own&~reference,harm=~own&reference,
                         extra_hit=own&extra,selected_extra=choice>=31,swapped=swapped,changed=choice!=ref,
                         win=own&~swapped,lose=swapped&~own)
            pair=dict(diff_choice=choice!=choice[mate],upper_same=both,upper_independent=separate,
                      must_split=separate>both,captured=achieved>both)
            for v in range(7):
                valid=scene==v if v!=6 else scene>=0
                paired=valid&(code<18)
                out={k:float(val[valid].double().sum()) for k,val in outcome.items()}
                out.update({k:int(val[paired].sum()) for k,val in pair.items()})
                assert out['correct']-out['reference']==out['fix']-out['harm']
                assert out['correct']-out['swapped']==out['win']-out['lose']
                assert out['upper_independent']==out['possible']
                rows.append(dict(side=side,key=key,rule=rule,scene=v,**out))
print(json.dumps(rows))
