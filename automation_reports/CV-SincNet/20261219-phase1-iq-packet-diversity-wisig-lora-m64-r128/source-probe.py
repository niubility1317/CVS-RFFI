"""Frozen source-only comparison with the same 300 fresh packets across folds."""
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
        for v in ([2,5,6] if where=='fresh' else [6]):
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


def coverage(lead,x,obs,rx,scene,ref,values):
    row=torch.arange(len(x))
    hit=obs[:,:,0].bool()
    anchor=hit[row,ref]
    delta=hit.float()-anchor.float()[:,None]
    for key in train.group(lead):
        rule=m.config(key)['rule']
        choice=m.select(values[:,:,:,:5],ref,rule)
        for v in range(7):
            keep=scene==v if v!=6 else scene>=0
            d=delta[row[keep],choice[keep]]
            probes.append(dict(side=side,key=key,rule=rule,scene=v,n=int(keep.sum()),
                               reference=int(anchor[keep].sum()),fix=int((d>0).sum()),
                               harm=int((d<0).sum()),net=int(d.sum()),
                               changed=int(((choice!=ref)&keep).sum()),
                               possible=int(((delta>0).any(1)&keep).sum()),
                               exposed=int(((delta<0).any(1)&keep).sum())))


folds=[]
probes=[]
fresh=held()
x,obs,info,_,ref,_,_=train.bank(side)
half=len(info)//2
mask=train.schedule(info[:half],0,False)
selected=torch.zeros(len(info),dtype=torch.bool)
selected[mask]=True
original=torch.arange(len(info))<half
for lead in ('AST16',*train.ARMS[::8]):
    historical=lead=='AST16'
    model=load(prior if historical else train,lead)
    output=forward(model,fresh[0],fresh[4])
    summarize(lead,'fresh',*fresh[1:],output)
    if not historical:
        coverage(lead,*fresh,output)
    del output
    active=original if historical else selected
    rotated=not historical and train.config(lead)['rotate']
    for included in (True,False):
        choose=active if included else ~active
        ids=((info[:,3]>=0)&choose).nonzero().flatten()
        assert len(ids)==21600
        population='trained' if included else ('other_packet' if historical else
                    'trained_second' if rotated else 'other_draw')
        features=forward(model,x[ids],ref[ids])
        summarize(lead,population,obs[ids],info[ids,1],info[ids,3],ref[ids],features)
        del features
print(json.dumps(dict(folds=folds,probes=probes),allow_nan=False))
