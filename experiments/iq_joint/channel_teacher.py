"""The original paired cache contains the channel output before independent additive noise."""
import time
import torch
import bindings as b
import direct_paired_run as original
import btl1_residual_run as bank
from midpoint_edit import indices,take

MID = b.RUNS/"20261226-phase1-iq-midpoint-wisig-lora-m8-r01"


def select(block,shard):
    ids = block["ids"].reshape(150,18,-1)
    if (not torch.equal(ids[:,:,0],ids[:,:1,0].expand(-1,18))
            or ids[:,0,0].unique().numel()!=150):
        raise ValueError("Invalid packet order")
    rows = torch.arange(150)
    picks = []
    # Same six rows as the actual LCD6 input construction.
    for i,n in enumerate((2,2,4,2,2,6)):
        mask = ids[:,:,3]==i
        if not (mask.sum(1)==n).all():
            raise ValueError("Incorrect source simulation grid")
        pos = mask.nonzero()[:,1].reshape(150,n)
        picks.append(18*rows+pos[rows,(rows+shard)%n])
    ix = torch.stack(picks,1).flatten()
    return ids[:,0,0],block["s"][ix],block["raw"][0][0][:,ix]


def channel(side,j,ids,item,keys):
    shard = j%8
    blocks = original.cache(side,shard,ids[shard])
    values = [select(blocks[original.schedule(True,e,shard)[0]],shard)
              for e in (2*(j//8),2*(j//8)+1)]
    physical,signals,observations = zip(*values)
    if not torch.equal(item["ids"],torch.cat(physical)):
        raise ValueError("Channel teacher IDs do not match the student")
    y = item["data"]["y"]
    observed = torch.cat(observations,1)
    if not all(torch.equal(observed[j,keys],y[keys+1800*j]) for j in (0,1)):
        raise ValueError("Recreated channel and both noise views must share packet and scene")
    return torch.cat(signals)[keys]


def cache(root,side,j,train,noiseless):
    name = root/side/f"channel{j}.pt" if noiseless else MID/side/f"midpoint{j}.pt"
    keys,w = torch.load(str(name),map_location="cpu",weights_only=True,mmap=True)
    if not torch.equal(keys,indices(train)) or w.shape!=(1440,b.N[side]):
        raise ValueError("Wrong teacher or receiver assignment")
    return keys,w


@torch.no_grad()
def smoke(side,j,ids,item,train,parent,ix):
    keys = indices(train)
    signal = channel(side,j,ids,item,keys)
    paired = item["data"]["y"]
    trial = .5*(paired[ix[:12]]+paired[ix[:12]+1800])
    old = take(cache(None,side,j,train,False),ix)
    torch.testing.assert_close(parent(trial.cuda()),old.cuda(),atol=.002,rtol=.002)
    return parent(take((keys,signal),ix).cuda())


@torch.no_grad()
def build(root,side,parent,reader,ids,groups,held_rx,split):
    started = time.monotonic()
    totals = torch.zeros((6,6),dtype=torch.long)
    for j in range(16):
        item = bank.source(side,j,ids)
        train,_ = split(item,groups,held_rx)
        keys,mid = cache(root,side,j,train,False)
        signal = channel(side,j,ids,item,keys)
        chunk = 24 if side=="lora" else 128
        w = torch.cat([parent(part.cuda()).cpu() for part in signal.split(chunk)])
        if not w.isfinite().all() or not mid.isfinite().all():
            raise ValueError("Invalid source waveform")
        with (root/side/f"channel{j}.pt").open("xb") as f:
            torch.save((keys,w),f)
        goal = item["clean"][train].argmax(1).repeat_interleave(6)
        def agreement(waves):
            return torch.cat([reader(p.cuda()).argmax(1).cpu() for p in waves.split(chunk)])==goal
        old = (item["data"]["teacher_scores"][keys].argmax(1)==goal)
        half,free = agreement(mid),agreement(w)
        obs = torch.stack((old,half,free,~half&free,half&~free,~old&~free),1)
        totals += obs.reshape(240,6,6).sum(0)
        print("CHANNEL",side,j+1,(j+1)*1440,flush=True)
    return dict(channels=23040,channel_seconds=time.monotonic()-started,
                columns=["original","half_noise","noise_free","gain_over_half","loss_vs_half","both_missed"],
                by_view=dict(zip(b.VIEWS[1:],totals.tolist(),strict=True)))
