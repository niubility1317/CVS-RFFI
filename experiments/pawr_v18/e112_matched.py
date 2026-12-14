"""Full-rate E112-compatible LoRa restoration, separate from the classifier."""
import torch
from torch import nn
if __package__:
    from .direct_model import ChirpTracker
    from .chirp_recovery import ChirpRecovery
    from ..pamf_lora_main.w24_packet_unet import PacketUNet
    from ..pamf_lora_main.w24_native_spectral_innovation import SpectralInnovation
else:
    from direct_model import ChirpTracker
    from chirp_recovery import ChirpRecovery
    from w24_packet_unet import PacketUNet
    from w24_native_spectral_innovation import SpectralInnovation


class MatchedGain(nn.Module):
    """Recreate the supplement's 2026121477 E112 refit without constructing an unrelated DURA."""
    def __init__(self):
        super().__init__()
        self.tracker=ChirpTracker()
        self.core=PacketUNet(across_chirps=True,center=1024)
        self.core.innovation=SpectralInnovation(phase_aware=True)

    def forward(self, y):
        frames=y.unflatten(-1,(8,1024))
        tracked,rot,quality=self.tracker.track(torch.stack((frames.real,frames.imag),2))
        rms=tracked.abs().square().mean(-1,keepdim=True).clamp_min(1e-8).sqrt()
        obs=tracked/rms
        edges=torch.cat((frames[...,:24],frames[...,-24:]),-1)
        estimate=self.core(obs,quality.unsqueeze(-1),rms,edges)[-1]
        delta=.5*(estimate-obs)
        coarse=y+(delta*rot*rms).flatten(-2)
        innovation=self.core.innovation(obs,obs+delta)
        return coarse+(innovation*rot*rms).flatten(-2)


def menu(y, a, b):
    def splice(u,v):
        return torch.cat((u[:,:1024],v[:,1024:]),1)
    # The first and steady choices are independently represented, including both raw options.
    return torch.stack((y,a,b,splice(a,b),splice(b,a),splice(y,a),splice(a,y),
                        splice(y,b),splice(b,y),.5*(a+b),.5*(y+a),.5*(y+b)),1)


def evidence(y, a, b):
    # Only per-packet features. No labels, model outputs from E112, or receiver identifiers.
    stack=torch.stack((y,a,b,a-y,b-y,a-b),1)
    energy=y.abs().square().mean(1).clamp_min(1e-14)
    z=stack/energy.sqrt()[:,None,None]
    power=torch.fft.fft(z,norm="ortho").abs().square()
    freq=torch.fft.fftfreq(y.shape[-1],device=y.device).abs()
    pieces=[torch.log(power[:,:,freq>cut].mean(2).clamp_min(1.e-10)) for cut in (.08,.19,.29)]
    frames=z.unflatten(-1,(8,1024))
    for x in (frames[:,:,0:1],frames[:,:,1:7]):
        for segment in (x,x[...,:24],x[...,1000:]):
            pieces.append(segment.abs().square().mean((2,3)).clamp_min(1e-10).log())
    pieces.append((pieces[-6]-pieces[-3]).abs())
    return torch.cat(pieces,1)


def choose(y,a,b,policy):
    x=evidence(y,a,b)
    predictions=[]
    for mu,sd,beta,offset in policy:
        predictions.append(((x-mu)/sd).clamp(-4,4)@beta+offset)
    scores=torch.stack(predictions)
    idx=scores.mean(0).argmax(1)
    return menu(y,a,b)[torch.arange(len(y),device=y.device),idx],idx


class Recovery:
    """One file, complex64 [B,8192] or float32 [B,2,8192], same output layout."""
    def __init__(self, path, device="cpu"):
        state=torch.load(path,map_location="cpu",weights_only=True)
        self.gain=MatchedGain()
        self.dual="policy" in state
        self.gain.load_state_dict(state["gain"] if self.dual else state,strict=True)
        self.gain.to(device).eval().requires_grad_(False)
        if self.dual:
            self.second=ChirpRecovery()
            self.second.load_state_dict(state["second"],strict=True)
            self.second.to(device).eval().requires_grad_(False)
            self.policy=[tuple(v.to(device) for v in h) for h in state["policy"]]

    @torch.no_grad()
    def __call__(self,x):
        iq=x.ndim==3 and x.shape[1:]==(2,8192) and x.dtype==torch.float32
        y=torch.complex(x[:,0],x[:,1]) if iq else x
        if y.ndim!=2 or y.shape[1]!=8192 or y.dtype!=torch.complex64:
            raise ValueError("Expected 8192 samples per LoRa packet")
        a=self.gain(y)
        out=choose(y,a,self.second(y)[2],self.policy)[0] if self.dual else a
        return torch.stack((out.real,out.imag),1) if iq else out
