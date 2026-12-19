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
# No query. Rebuild all training pair indices and then compare crossed branches on source IQ.
data,info,lookup,_,rate,_=rotation.bank(side)
base=[z[:len(info)] for z in data]
ninth=rotation.load_records(side,base,'audit')
idx=lookup[:,0]
rx=info[idx,1]
scene=info[idx,3]
audit=(ninth[0],ninth[1],rx,scene,ninth[2])
fresh=held()
proof=[]
for all_scenes in [False,True]:
    channels=(scene==2)|(scene==5)|all_scenes
    gen=torch.Generator().manual_seed(rotation.SEED)
    past=[]
    for epoch in range(16):
        rows,chan=rotation.epoch_rows(info,lookup,channels,gen,epoch)
        a,b0=rows[:,:72],rows[:,72:144]
        assert a.numel()==10800 and (a!=b0).all()
        assert (chan.flatten().sort().values==torch.arange(10800)).all()
        for z in [a,b0]:
            assert torch.equal(data[2][z][:,:,[0,1,3]],info[idx[chan]][:,:,[0,1,3]])
            assert torch.equal(data[2][z][:,:,2]%18,info[idx[chan]][:,:,2])
            assert torch.equal(data[5][z],data[5][idx[chan]])
        assert torch.equal(data[2][rows[:,144:],2],torch.full((150,4),36))
        past.append(rows[:,:144].flatten())
        if epoch%4==3:
            all_idx,counts=torch.cat(past).unique(return_counts=True)
            assert len(all_idx)==(86400 if all_scenes else 57600)
            assert int((counts==4).sum())==(0 if all_scenes else 9600)
            assert int((counts==1).sum())==(86400 if all_scenes else 48000)
            assert set(data[2][all_idx,0].unique(return_counts=True)[1].tolist())==({72} if all_scenes else {48})
            proof.append(dict(side=side,global_rotation=all_scenes,cycle=epoch//4,n=len(all_idx),
                              once=int((counts==1).sum()),four=int((counts==4).sum())))
            past=[]
del data,base,ninth

def values(run,lead,observed):
    x,_,_,_,ref=observed
    net=load(run,lead)
    torch.testing.assert_close(net.constant,rate)
    chunks=[]
    for j in range(0,len(x),256):
        sl=slice(j,j+256)
        out=net(x[sl],ref[sl])
        v=nr.scores(out,ref[sl],population=run.config(lead).get('population',False))
        chunks.append(v[:,:,:,[0,2]])
    return torch.cat(chunks,1)


def assess(label,source,branches):
    x,obs,rx,scene,ctrl=source
    hit=obs[:,:,0]
    delta=hit-hit.gather(1,ctrl[:,None])
    active=ctrl!=0
    grid=x.new_tensor(m.prior.joint.GRID)
    family=x[:,-33:-1].reshape(len(x),2,16)
    row=torch.arange(len(x))
    time_ix=[0,*m.prior.TIME]
    for first,second in branches:
        lhs=branches_map[first][...,0]
        rhs=branches_map[second][...,1]
        q=torch.zeros((*lhs.shape,5))
        q[...,0]=lhs
        q[...,2]=rhs
        pick=m.select(q,ctrl,'base_fixed')
        assert pick.max()<len(grid)
        policy=grid[pick]
        coeff=family[row,policy[:,0].long()]
        weights=torch.cat((coeff[:,:8]*policy[:,1:2],coeff[:,8:]*policy[:,2:3]),1)
        neg=(weights<0).any(1)
        plus=(weights>0).any(1)
        moved=pick!=ctrl
        lscale=lhs[:,:,time_ix].abs().mean((0,2))
        rscale=rhs[:,:,time_ix].abs().mean((0,2))
        state=hit[row,pick]-hit[row,ctrl]
        for scene_id in [2,5,6]:
            keep=scene==scene_id if scene_id!=6 else scene>=0
            mode,count=pick[keep].unique(return_counts=True)
            choices=mode[count.argmax()]
            rows.append(dict(side=side,panel=label,base=first,conditional=second,scene=scene_id,
                            n=int(keep.sum()),changed=int(moved[keep].sum()),negative=int(neg[keep].sum()),
                            positive=int(plus[keep].sum()),zero=int((~neg[keep]&~plus[keep]).sum()),
                            top=int(choices),top_count=int(count.max()),fixed_scale=float(rscale[keep].mean()),
                            base_scale=float(lscale[keep].mean()),fix=int((state[keep]>0).sum()),
                            harm=int((state[keep]<0).sum()),net=int(state[keep].sum())))


rows=[]
for label,source in [('ninth',audit),('held_packet',fresh)]:
    branches_map={'PDV0':values(train,'PDV0',source)}
    for group in rotation.ARMS[::8]:
        branches_map[group]=values(rotation,group,source)
    crossed=[('PDV0','PDV0')]
    for group in rotation.ARMS[::8]:
        crossed.extend([(group,group),(group,'PDV0'),('PDV0',group)])
    assess(label,source,crossed)
print(json.dumps(dict(audit=proof,outcomes=rows),allow_nan=False))
