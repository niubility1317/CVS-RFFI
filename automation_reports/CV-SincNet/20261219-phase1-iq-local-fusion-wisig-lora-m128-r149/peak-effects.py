"""Source-only diagnostic holding the dechirp peak at the base IQ index."""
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
    response=reader.r.response
    assert type(response).__name__=="ChirpResponse" and response.fft_size==1024
    def peaks(v):
        inp=v.flatten(0,1)
        z=torch.complex(inp[:,0],inp[:,1])
        mag=torch.fft.fft(z*response.chirp.to(z.dtype).conj(),n=response.fft_size).abs()
        first,second=mag.topk(2,dim=1).values.unbind(1)
        return mag.argmax(1).view(len(v),6),(1-second/first.clamp_min(1.e-8)).view(len(v),6)
    def response_at(x,forced):
        # Preserve native energy, phase, concentration and waveform. Replace only the peak index.
        z=torch.complex(x[:,0],x[:,1])
        chirp=response.chirp.to(z.dtype)
        w=z*chirp.conj()
        spectrum=torch.fft.fft(w,n=response.fft_size)
        phase=-2j*torch.pi*forced[:,None]*torch.arange(response.samples,device=x.device)/response.fft_size
        correction=phase.exp().to(z.dtype)
        gain=(w*correction).mean(dim=-1)
        nrg=z.abs().square().mean(dim=-1).clamp_min(1.e-12)
        quality=gain.abs().square()/nrg
        reference=torch.fft.fft(chirp)[response.bins]
        observed=torch.fft.fft(z*correction)[:,response.bins]
        aligned=observed*reference.conj()/reference.abs().square().clamp_min(1.e-6)
        relative=aligned*gain.conj()[:,None]/gain.abs().square().clamp_min(1.e-6)[:,None]
        residual=relative-1
        bounded=residual/(1+residual.abs().square()/16).sqrt()
        c=(w[:,1:]*w[:,:-1].conj()).sum(-1).abs()/((response.samples-1)*nrg)
        concentration=spectrum.abs().amax(dim=-1)/spectrum.abs().sum(dim=-1).clamp_min(1.e-8)
        cp=z[:,response.samples//4:3*response.samples//4].abs().square().mean(-1)/nrg
        feat=torch.cat((bounded.real,bounded.imag,torch.stack((quality,c,concentration,torch.zeros_like(c),cp),dim=1)),dim=1)
        return reader.r.response_projection(feat)*reader.r.response_gain.tanh()

    def roll(z):
        return torch.cat(z.chunk(2)[::-1])
    rows=[]
    for scene,view in enumerate(b.VIEWS[1:]):
        data=np.load(b.source_parent(side)/'R0'/(view+'.npy'),mmap_mode='r',allow_pickle=False)
        rng=torch.Generator(device="cuda").manual_seed(2026123690+scene)
        blocks=[]
        for j in range(0,300,16):
            sl=slice(j,j+16)
            y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
            twin=s+rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
            obs=torch.cat((y,twin))
            clean_input=exact(clean[sl])
            label=reader(clean_input)[0].argmax(1).repeat(2)
            ideal=peaks(clean_input)[0].repeat(2,1)
            a,waves,values=model.proposals(obs)
            whole=torch.cat((a[:,None],waves),1)
            details=[]
            for v in whole.flatten(0,1).split(64):
                inputs=exact(v)
                z,joint,f,*_=reader(inputs)
                freq,lead=peaks(inputs)
                details.append((z,joint,f[:,:,5].mean(1),freq,lead,inputs))
            z,joint,branch,freq,lead,flat=[torch.cat(w).view(len(obs),6,-1) for w in zip(*details,strict=True)]
            inp=flat.reshape(-1,2,256)
            native=response_at(inp,freq.flatten()).view(len(obs),6,6,-1).mean(2)
            torch.testing.assert_close(native,branch,rtol=2.e-5,atol=2.e-6)
            forced=freq[:,:1].expand(-1,6,-1)
            fixed=response_at(inp,forced.flatten()).view(len(obs),6,6,-1).mean(2)
            # With the native index unchanged there is exactly zero intervention.
            swapped=reader.r.classify_features((joint+(fixed-native)).flatten(0,1)).view_as(z)
            assert (swapped[:,0].argmax(1)==z[:,0].argmax(1)).all()
            match=z.argmax(2)==label[:,None]
            same=swapped.argmax(2)==label[:,None]
            initial=match[:,0]
            source=freq[:,0]
            for arm in range(1,6):
                vote=match[:,arm]
                undo=same[:,arm]
                change=source!=freq[:,arm]
                moved=change.any(1)
                fixed=vote&~initial
                lost=~vote&initial
                prior_shift=source!=ideal
                after_shift=freq[:,arm]!=ideal
                # Count agreement with the clean decision, not transmitter truth.
                d=dict(moved=moved,segments=change.sum(1),prior_wrong_peak=prior_shift.sum(1),
                       after_wrong_peak=after_shift.sum(1),recovered_peak=(prior_shift&~after_shift).sum(1),
                       damaged_peak=(after_shift&~prior_shift).sum(1),
                       close_move=((lead[:,0]<.01)&change).any(1),
                       partner_changed=(roll(freq[:,arm])!=freq[:,arm]).any(1),
                       fix=fixed,harm=lost,fix_switched=fixed&moved,harm_switched=lost&moved,
                       swap_fix=undo&~vote,swap_harm=~undo&vote,
                       swap_fix_switched=undo&~vote&moved,swap_harm_switched=~undo&vote&moved,
                       swap_flip=(swapped[:,arm].argmax(1)!=z[:,arm].argmax(1)),
                       removed_fix=fixed&~undo,removed_harm=lost&undo)
                blocks.append((arm,torch.stack(torch.stack(tuple(d.values()),1).chunk(2)).cpu()))
        for arm in range(1,6):
            split=torch.cat([t for i,t in blocks if i==arm],1)
            assert split.shape==(2,300,len(d))
            for draw,v in zip(("original","redraw"),split,strict=True):
                rows.append(dict(side=side,key=key,arm=arm,scene=view,draw=draw,n=len(v),
                            **dict(zip(d,v.long().sum(0).tolist(),strict=True))))
    reader.close()
    guard.end_reader(ref)
    print(json.dumps(rows,allow_nan=False))


if __name__=="__main__":
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
