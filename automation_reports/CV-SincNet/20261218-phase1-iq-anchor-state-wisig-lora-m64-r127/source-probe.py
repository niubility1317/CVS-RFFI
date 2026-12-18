"""Single-held-receiver replay using the frozen measured bank. No query or TX truth."""
import json,sys,os
os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.path.insert(0,sys.argv[1])
import torch
import anchor_state_run as run
m=run.m
torch.set_num_threads(2)
torch.set_grad_enabled(False)
rows=[]
diag=[]
for side in ('lora','wisig'):
    if side=='wisig':
        import rx_run
        rx_run.bind()
    data,counts=run.old.bank(side)
    x,obs,info,stable,ref,classes,pred=data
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
        net=m.StatusNet().eval()
        net.load_state_dict({k[5:]:v for k,v in q.items() if k.startswith('head.')},strict=True)
        held=[]
        states=[]
        conditional=[]
        for j in range(0,n,256):
            sl=slice(j,j+256)
            outputs=net(x[sl],ref[sl])
            out=m.scores(outputs,ref[sl])
            states.append(outputs[1][rx[sl],torch.arange(len(out[0])),0].sigmoid())
            conditional.append(outputs[2][rx[sl],torch.arange(len(out[0]))])
            held.append(out[rx[sl],torch.arange(len(out[0]))])
        all_scores=torch.cat(held)
        assert all_scores.isfinite().all()
        def auc(logit,flag):
            # Exact half credit for ties in the empirical concordance.
            values,order=logit.flatten().sort()
            pos=flag.flatten()[order].double()
            idx=torch.unique_consecutive(values,return_inverse=True)[1]
            yes=torch.bincount(idx,weights=pos)
            no=torch.bincount(idx,weights=1.-pos)
            if not yes.sum() or not no.sum():return None
            return float((yes*(no.cumsum(0)-.5*no)).sum()/(yes.sum()*no.sum()))
        base,blend,fixed,status=all_scores.unbind(-1)
        held_p=torch.cat(states)
        logits=torch.cat(conditional)
        fix,harm=(logits-torch.tensor(m.BOOST).log()).sigmoid().unbind(-1)
        const=net.constant[rx]
        torch.testing.assert_close(const,m.prior_rate(obs,ref,rx)[rx])
        exact=m.advantage(reference.float()[:,None],logits)
        actual_switch=pred!=pred[i,ref][:,None]
        any_switch=actual_switch.any(1)
        impact=(delta!=0).any(1)
        valid=torch.arange(m.N)[None]!=ref[:,None]
        def average(d):
            return (d*valid).sum(1)/(m.N-1)
        fields=dict(n=torch.ones(n),reference=reference,old_possible=before,possible=after,
                    extra=extra,actual_flip=average(actual_switch),predicted=held_p,fixed=const,
                    brier=(held_p-reference.float()).square(),prior_brier=(const-reference.float()).square(),
                    base_error=average((base-delta).square()),blend_error=average((blend-delta).square()),
                    status_error=average((status-delta).square()),zero_error=average(delta.square()),
                    dir_correct=((status*delta)>0).sum(1),dir_count=(delta!=0).sum(1))
        def net_gain(scores,ix,rows):
            active=scores.scatter(1,ref[:,None],0.)[rows][:,ix]
            value,which=active.max(1)
            pick=torch.where(value>0,ix[which],ref[rows])
            d=delta[rows,pick]
            return [int((d>0).sum()),int((d<0).sum()),int(d.sum())]
        for v in range(7):
            mask=(scene==v) if v!=6 else scene>=0
            group=mask&any_switch
            sub=mask&impact
            pos=mask[:,None]&(delta!=0)
            codes=(mask[:,None]&valid)
            for label,ix in [('time',torch.tensor([0,*m.prior.TIME])),('all',torch.arange(m.N))]:
                keep=torch.zeros(m.N,dtype=torch.bool)
                keep[ix]=True
                active=pos&keep[None]
                ixrows=i[mask]
                row=dict(side=side,key=lead,scene=v,scope=label,n=len(ixrows),
                         hits=int(reference[mask].sum()),changed=int(group.sum()),effective=int(sub.sum()),
                         brier=float(fields['brier'][mask].mean()),fixed_brier=float(fields['prior_brier'][mask].mean()),
                         auc=auc(held_p[mask],reference[mask]),switch_auc=auc(held_p[group],reference[group]),
                         sign_auc=auc(status[active],delta[active]>0),fixed_auc=auc(fixed[active],delta[active]>0),
                         state_auc=auc((1.-held_p[:,None]).expand_as(status)[active],delta[active]>0),
                         rescue_avail=int(((delta[:,ix]>0).any(1)&mask).sum()),
                         risk_avail=int(((delta[:,ix]<0).any(1)&mask).sum()))
                # Oracle substitutions are diagnostics only. Labels never leave the source bank.
                for name,scores in [('fixed',fixed),('status',status),('exact',exact),('swapped',m.advantage(held_p[mate,None],logits))]:
                    gained,lost,net=net_gain(scores,ix,ixrows)
                    row.update({name+'_fix':gained,name+'_harm':lost,name+'_net':net})
                diag.append(row)
        for key in run.group(lead):
            rule=run.config(key)['rule']
            choice=m.select(all_scores[None],ref,rule)
            own=hit[i,choice]
            swapped=hit[i,choice[mate]]
            achieved=own.long()+own[mate].long()
            if rule in ('status_time','constant_time','status_all'):
                scope='all' if rule=='status_all' else 'time'
                for line in diag[-14:]:
                    if line['scope']!=scope:continue
                    where=scene>=0 if line['scene']==6 else scene==line['scene']
                    pick='fixed' if rule=='constant_time' else 'status'
                    assert line[pick+'_fix']==int((own&~reference&where).sum())
                    assert line[pick+'_harm']==int((~own&reference&where).sum())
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
print(json.dumps(dict(probe=rows,status=diag),allow_nan=False))
