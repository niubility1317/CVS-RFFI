"""Reproduce one source-only difference with 24-packet and paired batches."""
import json,sys
import torch
import numpy as np
from fit import policy,load
import local_fusion_run as r
import local_fusion as m
from detail_residual import rms
from fingerprint_preserve import margin
b=r.b


def auc(x,y):
    # Tie-aware probability of one recovery scoring higher than one harmful change.
    pos=x[y==1].double()
    neg=x[y==-1].double()
    if len(pos)==0 or len(neg)==0:return None
    return float(((pos[:,None]>neg).double()+.5*(pos[:,None]==neg).double()).mean())


@torch.no_grad()
def probe(side,index):
    if side=='wisig':
        import rx_run
        rx_run.bind()
    key=m.ARMS[index*8]
    p=b.RUNS/r.RUN/side/key
    meta=b.read(p/'frozen.json')
    assert all(meta[k]==v for k,v in r.metadata(side,key).items())
    model=load(p/'final.pt',m.Recovery(key,b.N[side])).eval().requires_grad_(False).cuda()
    ids=b.held_ids(side)
    assert len(ids)==len(np.unique(ids))==300
    clean=b.tensor(b.roles(side,'U_s')[0][ids])
    clean=clean/rms(clean)
    ref,exact,_=b.get_reader(side)
    guard=r.FrozenStudy('FG04')
    guard.begin_reader(ref)
    reader=r.FrozenReadout(side,ref)
    def read(w):
        out=[]
        for batch in w.split(64 if side=="lora" else 256):
            z,_,f,*_=reader(exact(batch))
            out.append(z)
        return torch.cat(out)
    assert side=='lora' and key=='LCF40'
    view="practical_low_urban"
    data=np.load(b.source_parent(side)/'R0'/(view+'.npy'),mmap_mode='r',allow_pickle=False)
    original=[]
    for start in range(0,300,24):
        sl=slice(start,start+24)
        x=clean[sl]
        y=b.tensor(data[sl,0])
        a,waves,values=model.proposals(y)
        z=m.choose("LCF43",a,waves,values)[0]
        original.append((read(x),read(a),read(z),z,a))
    ref0,anchor0,z0,out0,prior0=[torch.cat(v) for v in zip(*original,strict=True)]
    rng=torch.Generator(device='cuda').manual_seed(2026123695)
    twin=[]
    for j in range(0,300,16):
        sl=slice(j,j+16)
        y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
        other=s+rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
        obs=torch.cat((y,other))
        a,waves,values=model.proposals(obs)
        cat=torch.cat((a[:,None],waves),1)
        logits=read(cat.flatten(0,1)).view(len(obs),6,-1)
        n=len(y)
        twin.append((read(clean[sl]),logits[:n,0],logits[:n,4],waves[:n,3],a[:n]))
    ref1,anchor1,z1,out1,prior1=[torch.cat(v) for v in zip(*twin,strict=True)]
    assert torch.equal(ref0.argmax(1),ref1.argmax(1))
    label=ref0.argmax(1)
    def agree(z):
        return int((z.argmax(1)==label).sum())
    ix=torch.where(z0.argmax(1)!=z1.argmax(1))[0]
    # Reread the two waveform sets together at the original batch size.
    aligned=torch.cat([read(z) for z in out1.split(24)])
    def diff(v,w):
        return ((v-w)/rms(w)).abs().square().mean(-1).sqrt()
    def gap(z):
        pair=z[ix].topk(2).values
        return (pair[:,0]-pair[:,1]).tolist()
    res=dict(batch24=agree(z0),paired=agree(z1),paired_iq_read24=agree(aligned),
             different=int(len(ix)),anchor_agree=[agree(z) for z in (anchor0,anchor1)],
             conflicting_gap_24=gap(z0),conflicting_gap_pair=gap(z1),
             conflicting_relative_rms=diff(out0,out1)[ix].tolist(),
             conflicting_prior_rms=diff(prior0,prior1)[ix].tolist(),
             max_relative_rms=float(diff(out0,out1).max()),max_logit_abs=float((z1-z0).abs().max()),
             same_wave_max_logit_abs=float((z1-aligned).abs().max()))
    # Locate amplification without changing either network or reading a test packet.
    import inspect
    w=inspect.getclosurevars(exact).nonlocals["w"]
    data=torch.cat((out0[ix],out1[ix]))
    raw=np.from_dlpack(data.detach().contiguous().cpu())
    cut=w.dsp.aperture(raw)
    features=w.dsp.encode(cut,"full")
    waves=(cut[:,:,0]+1j*cut[:,:,1])*w.dsp.INVERSE
    mid=waves[:,:,:384]
    idx=np.argmax(np.abs(np.fft.fft(mid,axis=-1)),axis=-1)
    lag=36./384000
    k=((idx+192)%384-192)*1000
    phase=(mid[:,:,36:]*mid[:,:,:-36].conj()).mean(-1)
    hz=k+np.angle(phase*np.exp(-2j*np.pi*k*lag))/(2*np.pi*lag)
    def distance(x):
        if isinstance(x,torch.Tensor):
            x=np.from_dlpack(x.detach().contiguous().cpu())
        return float(np.linalg.norm(x[0]-x[1])/max(np.linalg.norm(x[0]),1.e-12))
    metrics=dict(iq=distance(raw),crop=distance(cut),features=distance(features),
                 peak_switch=int((idx[0]!=idx[1]).sum()),hz_max=float(abs(hz[0]-hz[1]).max()))
    inp=exact(data)
    logit,joint,layer,relation,weights=reader(inp)
    metrics.update(normalized=distance(inp),joint=distance(joint),logits=distance(logit),
                   margins=gap(z0)+gap(z1),predictions_differ=bool(logit[0].argmax()!=logit[1].argmax()),
                   branch={k:distance(layer[:,:,i]) for i,k in enumerate(('combined','seq','time','pa','freq','response','tf'))})
    # Source-only probes along the segment diagnose discontinuities.
    series=torch.linspace(0,1,33,device=data.device)
    path=data[0]+series[:,None]*(data[1]-data[0])
    norm=exact(path)
    l,j,f,_,_=reader(norm)
    def adjacent(v):
        sizes=(v[1:]-v[:-1]).flatten(1).norm(dim=1)/v[:-1].flatten(1).norm(dim=1).clamp_min(1.e-10)
        return dict(max=float(sizes.max()),median=float(sizes.median()),at=int(sizes.argmax()))
    metrics['path']=dict(normalized=adjacent(norm),joint=adjacent(j),logits=adjacent(l),
                              **{k:adjacent(f[:,:,i]) for i,k in enumerate(('combined','seq','time','pa','freq','response','tf'))})
    response=reader.r.response
    def find_peak(v):
        flat=v.flatten(0,1)
        z=torch.complex(flat[:,0],flat[:,1])
        w=z*response.chirp.to(z.dtype).conj()
        mag=torch.fft.fft(w,n=response.fft_size).abs()
        top=mag.topk(2,dim=-1).values
        return mag.argmax(-1).view(len(v),6),(1-top[:,1]/top[:,0]).view(len(v),6)
    peaks,lead=find_peak(inp)
    switches=peaks[0]!=peaks[1]
    first=(logit,joint,layer,relation,weights)
    second=tuple(x.flip(0) for x in first)
    actual=logit.argmax(1)
    results={}
    for tag,i in (("seq",1),("pa",3),("tf",6),("response",5)):
        new=reader.substitute(first,second,i)
        results[tag]=dict(flips=int((new.argmax(1)!=actual).sum()),max_residual_to_partner=float((new-logit.flip(0)).abs().max()))
    metrics["chirp_peak"]=dict(segments_changed=int(switches.sum()),index=torch.where(switches)[0].tolist(),
                          values=peaks[:,switches].tolist(),relative_lead=lead[:,switches].tolist(),fft_size=response.fft_size,
                          path_switches=int((find_peak(norm)[0].diff(dim=0)!=0).sum()),
                          response_type=type(response).__name__,swap=results)
    res['sensitivity']=metrics
    reader.close()
    guard.end_reader(ref)
    print(json.dumps(res,allow_nan=False))


if __name__=='__main__':
    policy()
    probe('lora',5)
