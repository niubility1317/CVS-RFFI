"""No fitting. Compare frozen readouts on original, ninth-noise and unseen-packet panels."""
import os,sys,json
from pathlib import Path
os.environ["CUDA_VISIBLE_DEVICES"]=""
sys.path.insert(0,sys.argv[1])
import torch
import packet_diversity_run as train
import anchor_state_run as prior
torch.set_num_threads(2)
torch.set_grad_enabled(False)
side=sys.argv[2]
if side=="wisig":
    import rx_run
    rx_run.bind()
b=train.b
m=train.m
root=b.RUNS/train.RUN/side


def held():
    pieces=[]
    for j in range(train.SHARDS):
        file=torch.load(str(root/f"held{j}.pt"),map_location="cpu",mmap=True,weights_only=True)
        assert file['side']==side and file['index']==j
        pieces.append(file['data'])
    x,obs,info,ctrl,label,pred=[torch.cat(v) for v in zip(*pieces,strict=True)]
    packet,rx,scene=info.unbind(1)
    assert torch.equal((packet*6+scene).sort().values,torch.arange(1800))
    assert torch.bincount(rx).tolist()==[360]*5
    assert torch.equal(obs[:,:,0].bool(),pred==label[:,None])
    assert ((scene>=0)&(scene<6)).all()
    for field in (rx,label):
        table=field[(packet*6+scene).argsort()].view(300,6)
        assert (table==table[:,:1]).all()
    return x,obs,rx,scene,ctrl


def auc(value,label):
    if not label.any() or label.all():
        return None
    order=value.argsort()
    index=torch.unique_consecutive(value[order],return_inverse=True)[1]
    pos=label[order].double()
    yes=torch.bincount(index,weights=pos)
    no=torch.bincount(index,weights=1.-pos)
    return float((yes*(no.cumsum(0)-.5*no)).sum()/(yes.sum()*no.sum()))


def load(run,key):
    path=b.RUNS/run.RUN/side/key
    metadata=b.read(path/"frozen.json")
    assert all(metadata[k]==v for k,v in run.metadata(side,key).items())
    assert metadata["updates"]==2400 and metadata["side"]==side
    assert metadata['reader_seed']==(2026092701 if side=='wisig' else 2026092702)
    assert not any(metadata[f] for f in ("target_reads","U_label_reads","f_updated"))
    state=torch.load(str(path/"final.pt"),map_location='cpu',mmap=True,weights_only=True)
    net=m.StatusNet().eval()
    net.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith("head.")},strict=True)
    return net


import noise_rotation_run as rotation
nr=rotation.m
probes=[]
directions=[]
teachers=[]


def measures(delta,chosen,keep):
    ix=keep.nonzero().flatten()
    d=delta[ix,chosen[ix]]
    return dict(fix=int((d>0).sum()),harm=int((d<0).sum()),net=int(d.sum()))


def evaluate(run,lead,net,name,source):
    x,obs,rx,scene,ctrl=source
    row=torch.arange(len(ctrl))
    hit=obs[:,:,0]
    anchor=hit[row,ctrl]
    delta=hit-anchor[:,None]
    pop=run.config(lead).get("population",False)
    preds=[]
    for j in range(0,len(x),256):
        sl=slice(j,j+256)
        output=net(x[sl],ctrl[sl])
        values=nr.scores(output,ctrl[sl],population=pop)
        pred=values if run is rotation else m.scores(output,ctrl[sl])
        preds.append((pred,values,output[1][...,0].sigmoid()))
    q,all_scores,prob=[torch.cat(a,1) for a in zip(*preds,strict=True)]
    assert q.isfinite().all()
    for key in run.group(lead):
        rule=run.config(key)['rule']
        choice=run.m.select(q,ctrl,rule)
        for v in range(7):
            keep=scene==v if v<6 else scene>=0
            probes.append(dict(side=side,panel=name,key=key,rule=rule,scene=v,n=int(keep.sum()),
                   reference=int(anchor[keep].sum()),possible=int(((delta>0).any(1)&keep).sum()),
                   at_risk=int(((delta<0).any(1)&keep).sum()),changed=int(((choice!=ctrl)&keep).sum()),
                   **measures(delta,choice,keep)))
    # Compute trained-receiver vs held-receiver on the same physical observations.
    for off in range(5):
        z=all_scores[(rx+off)%5,row]
        p=prob[(rx+off)%5,row]
        base,blend,fixed,status,shared,diff=z.unbind(-1)
        policy=.5*(base+fixed)
        net=.5*(shared+diff+fixed)
        decision=nr.select(z[None],ctrl,'base_fixed')
        for v in (2,5,6):
            keep=scene==v if v<6 else scene>=0
            impact=keep[:,None]&(delta!=0)
            gain=delta[impact]>0
            stats=dict(side=side,lead=lead,panel=name,offset=off,scene=v,n=int(keep.sum()),
                       eligible=int(impact.any(1).sum()),events=int(impact.sum()),
                       state=auc(p[keep],anchor[keep].bool()),brier=float((p[keep]-anchor[keep]).square().mean()))
            for score_key,value in [('base',base),('fixed',fixed),('status',status),('fusion',policy),
                                    ('common',shared),('deviation',diff),('sum',net)]:
                stats[score_key]=auc(value[impact],gain)
            directions.append(dict(**stats,**measures(delta,decision,keep)))


def diagnostic_teacher(lookup,data,audit,scene):
    # Training-only information. Assess what the exact response mean transfers to a new draw.
    measured=data[1][lookup][:,:,:,0]
    control=data[4][lookup]
    delta=measured-measured.gather(2,control[:,:,None])
    hit=audit[1][:,:,0]
    ref=audit[4]
    row=torch.arange(len(ref))
    initial=hit[row,ref]
    actual=hit-initial[:,None]
    old=measured[:,0,:].gather(1,control[:,:1]).flatten()
    for length in (1,2,4,8):
        avg=delta[:,:length].mean(1)
        for scope,ids in [('time',[0,*m.prior.TIME]),('all',list(range(m.N)))]:
            allowed=torch.zeros(m.N,dtype=torch.bool)
            allowed[ids]=True
            # Re-evaluate each action on the new draw, with the new reference at zero.
            value=avg.scatter(1,ref[:,None],0.).masked_fill(~allowed[None],-torch.inf)
            best,pick=value.max(1)
            pick=torch.where(best>0,pick,ref)
            for v in (2,5,6):
                keep=(scene==v) if v<6 else scene>=0
                eligible=(actual!=0)&keep[:,None]&allowed[None]
                teachers.append(dict(side=side,draws=length,scope=scope,scene=v,n=int(keep.sum()),
                              state_changed=int((keep&(initial!=old)).sum()),opportunities=int(((actual[:,ids]>0).any(1)&keep).sum()),
                              auc=auc(avg[eligible],actual[eligible]>0),**measures(actual,pick,keep)))


data,info,lookup,_,rate,_=rotation.bank(side)
base=[t[:len(info)] for t in data]
new=rotation.load_records(side,base,'audit')
idx=lookup[:,0]
rx=info[idx,1]
scene=info[idx,3]
original=(data[0][idx],data[1][idx],rx,scene,data[4][idx])
audit=(new[0],new[1],rx,scene,new[2])
assert len(idx)==10800 and (original[0]!=audit[0]).any(1).all()
diagnostic_teacher(lookup,data,audit,scene)
fresh=held()
del base,data,new
for run,arms in [(train,['PDV0','PDV8']),(rotation,rotation.ARMS[::8])]:
    for lead in arms:
        net=load(run,lead)
        if lead!='PDV8':
            torch.testing.assert_close(net.constant,rate)
        for name,inputs in [('original',original),('ninth',audit),('held_packet',fresh)]:
            evaluate(run,lead,net,name,inputs)
print(json.dumps(dict(probes=probes,directions=directions,teachers=teachers),allow_nan=False))
