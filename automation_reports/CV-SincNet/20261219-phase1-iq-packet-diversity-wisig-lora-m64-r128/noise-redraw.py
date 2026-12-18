"""Post hoc source-only third noise realization, no query, no fitting."""
import os,sys,json
from pathlib import Path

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


def forward(net,x,ctrl):
    pieces=[]
    for j in range(0,len(x),256):
        u=ctrl[j:j+256]
        out=net(x[j:j+256],u)
        scores=m.scores(out,u)
        parts=out[0][0][...,[4,5,6,8]].tanh()
        parts=parts-parts[:,torch.arange(len(u)),u][:,:,None]
        pieces.append(torch.cat((scores,parts,out[1][:,:,:1,None].sigmoid().expand(-1,-1,m.N,-1)),3))
    values=torch.cat(pieces,1)
    assert values.isfinite().all()
    return values


def summarize(key,where,obs,rx,scene,ref,values):
    row=torch.arange(len(rx))
    hit=obs[:,:,0].bool()
    anchor=hit[row,ref]
    delta=hit.float()-anchor.float()[:,None]
    teacher=obs[:,:,[1,2,3,5]]
    teacher=teacher-teacher[row,ref][:,None]
    usable=delta!=0
    cols=('base','blend','fixed','status','rank','margin','joint','seq','pa')
    for offset in range(5):
        y=values[(rx+offset)%5,row]
        prob=y[:,0,9]
        chosen=[m.select(y[None,:,:,:5],ref,rule) for rule in m.RULES[:4]]
        for v in ([2,5,6] if where in ('original','noise') else [6]):
            keep=(scene==v if v!=6 else scene>=0)
            pick=keep[:,None]&usable
            sample=pick.any(1)
            direction=delta[pick]>0
            record=dict(side=side,key=key,population=where,offset=offset,scene=v,
                        n=int(keep.sum()),eligible=int(sample.sum()),events=int(pick.sum()),
                        ref_hits=int((anchor&keep).sum()),status_auc=auc(prob[keep],anchor[keep]),
                        brier=float((prob[keep]-anchor[keep].float()).square().mean()),
                        possible=int(((delta>0).any(1)&keep).sum()))
            for k,name in enumerate(cols):
                record[name+'_direction']=auc(y[:,:,k][pick],direction)
                if k>=5:
                    record[name+'_teacher']=auc(teacher[:,:,k-5][pick],direction)
            for name,index in zip(cols[:4],chosen):
                d=delta[row[keep],index[keep]]
                record[name+'_fix']=int((d>0).sum())
                record[name+'_harm']=int((d<0).sum())
                record[name+'_net']=int(d.sum())
            folds.append(record)


from fingerprint_preserve import FrozenReadout
from frozen_guide_run import FrozenStudy

train.policy()
data=train.old.bank(side)[0]
x,obs,info,_,ref,_,_=data
plan=train.schedule(info,0,False)
include=(plan<len(info))&(info[:,2]<18)
assert int(include.sum())==5400
indices=include.nonzero().flatten()
assert info[indices,0].unique().numel()==600
print("SOURCE_ONLY",side,len(indices),flush=True)
model=train.assemble(side,train.ARMS[0]).cuda()
reader,exact,_=b.get_reader(side)
guard=FrozenStudy("FG04")
guard.begin_reader(reader)
teach=FrozenReadout(side,reader)
out=[]
g=torch.Generator(device='cuda').manual_seed(2026123191)
cursor=0
for part in range(4):
    records=[]
    for clean,y,s,state in train.old.batches(side,part):
        sl=slice(cursor,cursor+len(y))
        cursor+=len(y)
        assert torch.equal(info[sl],state.cpu())
        rows=include[sl].nonzero().flatten()
        if not len(rows):
            continue
        rows=rows.to(y.device)
        y,s,clean=y[rows],s[rows],clean[rows]
        std=(y-s).abs().square().mean(1,True).sqrt()
        z=s+std*torch.randn(s.shape,device=s.device,dtype=s.dtype,generator=g)
        records.append((clean,z))
    clean,received=[torch.cat(v) for v in zip(*records,strict=True)]
    assert len(received)==1350
    for start in range(0,len(received),15):
        r=slice(start,start+15)
        clean_target=teach(exact(clean[r]))
        anchor,(atoms,w,ctrl),ctx=model.prepare(received[r])
        effects,pred,labels=train.old.effects(teach,exact,clean_target,m.prior.joint.render(anchor,atoms,w))
        out.append([v.cpu() for v in (ctx,effects,ctrl,labels)])
    print("REPLAY",side,part,len(received),flush=True)
teach.close()
guard.end_reader(reader)
assert cursor==22200
features,observed,ctrl,labels=[torch.cat(q) for q in zip(*out,strict=True)]
assert torch.equal(labels,data[5][indices]) and observed.isfinite().all()
rx=info[indices,1]
scene=info[indices,3]
row=torch.arange(len(indices))
before=obs[indices,ref[indices],0]
after=observed[row,ctrl,0]
summary=dict(n=len(indices),reference_flips=int((before!=after).sum()),possible=int(((observed[:,:,0]>after[:,None]).any(1)).sum()))
folds=[]
for key in ['AST16',*train.ARMS[::8]]:
    net=load(prior if key=='AST16' else train,key)
    for name,u,v,w in [('original',x[indices],obs[indices],ref[indices]),('noise',features,observed,ctrl)]:
        values=forward(net,u,w)
        summarize(key,name,v,rx,scene,w,values)
        del values
assert len(folds)==150
with open("noise-"+side+".json","x") as f:
    json.dump(dict(summary=summary,folds=folds),f,allow_nan=False)
print('FRESH_NOISE_COMPLETE',side,summary,flush=True)
