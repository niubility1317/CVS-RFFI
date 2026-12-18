"""Single-held-receiver replay using the frozen measured bank. No query or TX truth."""
import json,sys,os
os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.path.insert(0,sys.argv[1])
import torch
import switch_cost_run as run
m=run.m
torch.set_num_threads(2)
torch.set_grad_enabled(False)
rows=[]
for side in ('lora','wisig'):
    if side=='wisig':
        import rx_run
        rx_run.bind()
    data,counts=run.bank(side)
    x,obs,info,stable,ref,classes,pred,features=data
    ids,rx,code,scene=info.unbind(1)
    n=len(x)
    i=torch.arange(n)
    hit=obs[:,:,0].bool()
    reference=hit[i,ref]
    delta=hit.float()-reference.float()[:,None]
    order=run.old.order(info,torch.Generator().manual_seed(333))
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
        net=m.SwitchSurface(run.config(lead)['geometry']).eval()
        net.load_state_dict({k[5:]:v for k,v in q.items() if k.startswith('head.')},strict=True)
        held=[]
        switches=[]
        for j in range(0,n,256):
            sl=slice(j,j+256)
            outputs=net(x[sl],features[sl],ref[sl])
            out=m.scores(outputs,ref[sl])
            switches.append(outputs[1][rx[sl],torch.arange(len(out[0]))])
            held.append(out[rx[sl],torch.arange(len(out[0]))])
        all_scores=torch.cat(held)
        assert all_scores.isfinite().all()
        base,blend,switch=all_scores.unbind(-1)
        actual_switch=pred!=pred[i,ref][:,None]
        event=(torch.cat(switches)[:,:,0]-torch.tensor(m.BOOST).log()).sigmoid()
        valid=torch.arange(m.N)[None]!=ref[:,None]
        def average(d):
            return (d*valid).sum(1)/(m.N-1)
        fields=dict(n=torch.ones(n),reference=reference,old_possible=before,possible=after,
                    extra=extra,actual_flip=average(actual_switch),estimated_flip=average(event),
                    brier=average((actual_switch.float()-event).square()),
                    base_error=average((base-delta).square()),blend_error=average((blend-delta).square()),
                    switch_error=average((switch-delta).square()),zero_error=average(delta.square()),
                    dir_correct=((switch*delta)>0).sum(1),dir_count=(delta!=0).sum(1))
        for key in run.group(lead):
            rule=run.config(key)['rule']
            choice=m.select(all_scores[None],ref,rule)
            own=hit[i,choice]
            swapped=hit[i,choice[mate]]
            achieved=own.long()+own[mate].long()
            outcome=dict(**fields,correct=own,fix=own&~reference,harm=~own&reference,
                         extra_hit=own&extra,selected_extra=choice>=31,swapped=swapped,changed=choice!=ref,
                         neutral=(pred[i,choice]!=pred[i,ref])&~own&~reference,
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
