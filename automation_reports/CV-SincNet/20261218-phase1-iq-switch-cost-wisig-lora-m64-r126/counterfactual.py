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
        cond=torch.cat(switches)[:,:,1:].softmax(2)
        dest=pred[i,ref]
        pfix=cond[:,:,0]
        phurt=cond[:,:,1]
        both_wrong=cond[:,:,2]
        direction=pfix-phurt
        known_direction=(~reference)[:,None].float()*pfix/(pfix+both_wrong).clamp_min(1.e-12)
        def auc(logit,flag):
            # Exact half credit for ties in the empirical concordance.
            values,order=logit.flatten().sort()
            pos=flag.flatten()[order].double()
            idx=torch.unique_consecutive(values,return_inverse=True)[1]
            yes=torch.bincount(idx,weights=pos)
            no=torch.bincount(idx,weights=1.-pos)
            if not yes.sum() or not no.sum():return None
            return float((yes*(no.cumsum(0)-.5*no)).sum()/(yes.sum()*no.sum()))
        for name,choices in [('time',[0,*m.prior.TIME]),('equal',[0,*m.prior.TIME,*range(31,43)]),
                             ('all',list(range(m.N)))]:
            mask=torch.zeros(n,m.N,dtype=torch.bool)
            mask[:,choices]=True
            mask[i,ref]=False
            def choose(v):
                value=v.masked_fill(~mask,-torch.inf)
                best,ix=value.max(1)
                return torch.where(best>0,ix,ref)
            chosen={'model':choose(event*direction),
                    'event':choose(actual_switch*direction),
                    'status':choose(event*known_direction),
                    'both':choose(actual_switch*known_direction)}
            if name=='time':
                assert torch.equal(chosen['model'],m.select(all_scores[None],ref,'switch_time'))
            gains=(hit&mask&~reference[:,None])
            hurts=(~hit&mask&reference[:,None])
            changes=actual_switch&mask
            for v in (2,5,6):
                valid=scene==v if v!=6 else scene>=0
                row=dict(side=side,lead=lead,policy=name,scene=v,n=int(valid.sum()),
                         base_disagree=int((valid&~reference).sum()))
                for label,status in [('fix',gains),('hurt',hurts),('move',changes)]:
                    ok=valid&status.any(1)
                    row[label+'_packets']=len(ids[ok].unique())
                    row[label+'_observations']=int(ok.sum())
                    row[label+'_actions']=int(status[valid].sum())
                for role,ix in chosen.items():
                    final=hit[i,ix]
                    win=valid&~reference&final
                    lose=valid&reference&~final
                    row[role+'_fix']=int(win.sum())
                    row[role+'_harm']=int(lose.sum())
                    row[role+'_net']=int(win.sum()-lose.sum())
                    assert row[role+'_fix']<=row['fix_observations']
                    if role in ('both','status'):assert not lose.any()
                a=valid[:,None]&mask
                directed=a&(gains|hurts)
                row['switch_auc']=auc(event[a],actual_switch[a])
                row['direction_auc']=auc(direction[directed],gains[directed])
                row['gain_auc']=auc(pfix[a&actual_switch&~reference[:,None]],hit[a&actual_switch&~reference[:,None]])
                rows.append(row)
print(json.dumps(rows,allow_nan=False))
