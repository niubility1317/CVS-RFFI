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
import branch_calibration_run as run
import branch_calibration as model

data,info,lookup,_,rate,_=rotation.bank(side)
original=[z[:len(info)] for z in data]
ninth=rotation.load_records(side,original,'audit')
idx=lookup[:,0]
rx=info[idx,1]
scene=info[idx,3]
audit=(ninth[0],ninth[1],rx,scene,ninth[2])
fresh=held()
del data,original,ninth
rows=[]
for lead in model.ARMS[::8]:
    path=b.RUNS/run.RUN/side/lead
    meta=b.read(path/'frozen.json')
    assert all(meta[k]==v for k,v in run.metadata(side,lead).items())
    assert meta['updates']==meta['trainable']==0
    net=run.load(path/'final.pt',model.Recovery(lead,b.N[side])).eval().requires_grad_(False)
    torch.testing.assert_close(net.fixed.constant,rate)
    torch.testing.assert_close(net.head.constant,rate)
    for panel,source in [('ninth',audit),('held_packet',fresh)]:
        x,obs,rx,scene,ref=source
        ix=torch.arange(len(x))
        hit=obs[:,:,0]
        truth=hit[ix,ref]
        potential=hit[:,[0,*m.prior.TIME]].max(1).values
        q=torch.cat([net.value(x[i:i+256],ref[i:i+256]) for i in range(0,len(x),256)],1)
        base=q.clone()
        base[...,0]=q[...,3]
        base[...,2]=q[...,4]
        current=m.select(base,ref,"base_fixed")
        trial=m.select(q,ref,"constant_time")  # channel 2 already holds the new blend
        prev=hit[ix,current]
        other=hit[ix,trial]
        change=current!=trial
        for key in model.group(lead):
            pick=model.select(q,ref,model.mapping(key)[1])
            chosen=hit[ix,pick]
            for v in range(7):
                keep=scene>=0 if v==6 else scene==v
                def count(mask):
                    return int((keep&mask).sum())
                fix=count(chosen>truth)
                harm=count(chosen<truth)
                gain=count(chosen>prev)
                loss=count(chosen<prev)
                mask=(prev==1)&(other==1)
                both=(prev==0)&(other==0)
                stats=dict(side=side,key=key,rule=model.mapping(key)[1],panel=panel,scene=v,
                         n=int(keep.sum()),possible=count(potential>truth),fix=fix,harm=harm,net=fix-harm,
                         gain=gain,loss=loss,vs_pdv=gain-loss,diff=count(change),kept=count(pick==current),
                         flip=count(pick!=ref),reroute=count((pick!=current)&(pick!=trial)),
                         new_fix=count(both&(chosen==1)),new_harm=count(mask&(chosen==0)),
                         from_pdv=count((prev>other)&(chosen==1)),from_blend=count((other>prev)&(chosen==1)),
                         pdv_only=count(prev>other),blend_only=count(other>prev))
                assert stats['vs_pdv']==stats['new_fix']-stats['new_harm']+stats['from_blend']+stats['from_pdv']-stats['pdv_only']
                rows.append(stats)
print(json.dumps(rows))
