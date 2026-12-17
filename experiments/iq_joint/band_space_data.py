"""Build same-side response shards and independent receiver covariance estimates."""
import numpy as np
import torch

import bindings as b
from band_space import describe,source_cov,spectral,make_bases
from coherent_consensus import phase_tie
from hard_draws import read_hard
from iq_inverse import delay,power
from many import extra_bank
from path_n5_run import load_trace
from refine_run import training_bank
from risk_field_run import draw_ids,load_order,entry,SHARDS,energy


SEED=2026121817
RUN="20261217-phase1-iq-band-space-wisig-lora-m20-r67"
VIEWS=25
EPOCHS=4
PAIRS=13
BATCH={"wisig":80,"lora":32}


def plan(uniform):
    # Six pairs fixed-channel/new-noise, five independent channel pairs,
    # and two comparisons with the original clean packet.
    a=list(range(12))+[17]
    bcodes=list(range(18,24))+list(range(12,17))+[24,24]
    codes=torch.tensor(list(zip(a,bcodes)))
    if uniform:
        codes=torch.where((codes>=12)&(codes<18),codes-12,codes)
    return codes


def alignment(side,z,x):
    return x if side=="wisig" else phase_tie(z,x,torch.zeros_like(z[:,:1].real))[0]


def source_row(net,side,x,y,signal,clean=False):
    desc,c=describe(y,net)
    noise=y-signal
    if side=="wisig" and not clean:
        noise,signal=delay(noise,-24),delay(signal,-24)
    # The reference is for the loss and never enters the single-packet forward.
    goal=alignment(side,desc[:,0],x)
    n=power(spectral(noise)).mean(-1)
    v,w=spectral(signal),spectral(goal)
    gain=(v*w.conj()).mean(-1)/(power(w).mean(-1)+.0001)
    reliability=(power(v).mean(-1)/(power(v).mean(-1)+n+.0001)).clamp(0,1)
    transfer=power(gain).clamp_max(4.)*reliability
    return desc,c,torch.stack((n.clamp_min(1.e-8).log()/6.,transfer),1),noise


@torch.no_grad()
def build(side,index,prior,smoke=False):
    src=b.source_parent(side)
    bank=training_bank(side,src)
    extra=extra_bank(side,len(bank))
    mates=np.load(src/"mate.npy",allow_pickle=False)
    nl=b.ROLES[side][0]
    groups,levels=load_order(side,src,mates,nl)
    ids=draw_ids(groups,mates,nl,SEED)[index].flatten()
    trace=load_trace(side,len(bank))
    hard,htags=read_hard(side,src,len(bank))
    gen=torch.Generator(device="cuda").manual_seed(SEED+index+1)
    n=200
    length=b.N[side]
    chunk=10 if side=="lora" else 40
    if not smoke:
        fields=torch.empty(n,VIEWS,5,length,dtype=torch.complex64)
        gates=torch.empty(n,VIEWS,1)
        stats=torch.empty(n,VIEWS,2,length//256,16)
        cov=torch.zeros(5,2,length//256,16,16,16,dtype=torch.complex128,device="cuda")
    base=b.tensor(bank[ids,0])
    for start in range(0,n,chunk):
        sl=slice(start,start+chunk)
        pos=ids[sl]
        g=start//40
        x=base[sl]
        if not smoke:
            cov[g,0]+=source_cov(x)
        for k in range(19):
            if k<12:
                slot,kind=divmod(k,2)
                values=bank[pos,1+2*kind:3+2*kind] if slot==0 else extra[pos,slot-1,kind]
                marks=trace[pos,slot,kind,:,11:13]
            elif k<18:
                values=hard[pos,k-12]
                marks=htags[pos,k-12,:,11:13]
            else:
                desc,c,m,_=source_row(prior,side,x,x,x,True)
                fields[sl,24],gates[sl,24],stats[sl,24]=desc.cpu(),c.cpu(),m.cpu()
                continue
            y,s=b.tensor(values[:,0]),b.tensor(values[:,1])
            tags=torch.frombuffer(bytearray(marks.tobytes()),dtype=torch.float32).reshape(marks.shape).cuda()
            torch.testing.assert_close(torch.stack((energy(s),energy(y-s)),2),tags,rtol=2.e-5,atol=2.e-6)
            obs=[(k,y)]
            if k<6:
                eps=torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=gen)
                obs.append((18+k,s+eps*power(y-s).mean(1,True).sqrt()))
            for code,current in obs:
                desc,c,m,noise=source_row(prior,side,x,current,s)
                if smoke:
                    return pos,current,x,desc,c,m
                fields[sl,code],gates[sl,code],stats[sl,code]=desc.cpu(),c.cpu(),m.cpu()
                if code<12:
                    # Estimate the common basis from only the original twelve draws.
                    cov[g,1]+=source_cov(noise)/12.
        print("PACKETS",side,index,start+chunk,n,flush=True)
    if not all(t.isfinite().all() for t in (fields,gates,stats,cov)):
        raise FloatingPointError("Nonfinite branch response")
    scenes=(levels[ids,None]+np.arange(12)[None,:]//2)%3+3*(np.arange(12)[None,:]%2)
    scenes=np.column_stack((scenes,np.tile([2,2,5,5,5,5],(n,1)),scenes[:,:6]))
    bundle=dict(side=side,source=src.as_posix(),parent=entry(side).as_posix(),seed=SEED,index=index,
                ids=torch.tensor(ids.tolist()),scene=torch.tensor(scenes.tolist()),x=base.cpu(),
                fields=fields,gates=gates,stats=stats,cov=cov.cpu())
    with (b.RUNS/RUN/side/f"shard{index}.pt").open("xb") as f:
        torch.save(bundle,f)


def cache(side,folder):
    data=[]
    for index in range(SHARDS):
        v=torch.load(str(folder/f"shard{index}.pt"),map_location="cpu",weights_only=True,mmap=True)
        if (v["side"],v["source"],v["parent"],v["seed"],v["index"])!=(
            side,b.source_parent(side).as_posix(),entry(side).as_posix(),SEED,index):
            raise ValueError("Wrong side or source for spectral responses")
        data.append(v)
    keys=("ids","scene","x","fields","gates","stats")
    buf={k:torch.cat([v[k] for v in data]) for k in keys}
    if len(buf["ids"].unique())!=800 or buf["fields"].shape!=(800,VIEWS,5,b.N[side]):
        raise ValueError("Expected 800 distinct training packets and 25 source waveforms each")
    buf["rx"]=torch.arange(5).repeat_interleave(40).repeat(SHARDS)
    moment=torch.stack([v["cov"] for v in data]).sum(0)
    bases=make_bases(moment)
    if not bases.isfinite().all():
        raise ValueError("Nonfinite shared basis")
    return buf,bases.cuda()


def exposure(side,buf,visits,uniform):
    result={}
    nl=b.ROLES[side][0]
    for role,keep,n in (("L",buf["ids"]<nl,200),("U",buf["ids"]>=nl,600)):
        v=visits[keep]
        if len(v)!=n or not (v.sum(1)==EPOCHS*26).all() or not (v[:,24]==EPOCHS*2).all():
            raise ValueError("Bad clean or replay coverage")
        c=v[:,:24]
        unique=(c>0).sum(1)
        scenes=[int(c[buf["scene"][keep]==i].sum()) for i in range(6)]
        want=[4]*6 if uniform else [3,3,5,3,3,7]
        if scenes!=[i*n*EPOCHS for i in want] or not (unique==(18 if uniform else 24)).all():
            raise ValueError("Bad scene balance or unique observation count")
        result[role]=dict(packets=n,unique=int(unique.sum()),min_views=int(unique.min()),
                          corrupt=int(c.sum()),clean=int(v[:,24].sum()),scenes=scenes,
                          new_unique=int((c[:,12:18]>0).sum()),fresh_hard=int(c[:,12:18].sum()),
                          noise_twins=int(c[:,18:].sum()))
    return result
