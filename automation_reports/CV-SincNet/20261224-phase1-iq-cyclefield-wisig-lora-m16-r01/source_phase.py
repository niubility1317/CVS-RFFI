"""Read-only source analysis for CGR. Never exported to an inference process."""
import json
import sys
import torch
from band_repair import align, rms
import btl1_residual_run as bank
import pagr_direct_run as parent


@torch.no_grad()
def ramp(u, v):
    # Fit the relative carrier of a known source pair, at 1/16 cycle per packet.
    n = u.shape[1]
    d = (v*u.conj()).reshape(len(u),-1,32).mean(-1)
    bins = 16*d.shape[1]
    peak = torch.fft.fft(d,n=bins).abs().argmax(1)
    freq = torch.fft.fftfreq(bins,device=u.device)[peak]/32
    angle = 2*torch.pi*freq[:,None]*torch.arange(n,device=u.device)
    return align(u*torch.polar(torch.ones_like(angle),angle),v),freq*n


def statistics(x,z):
    x,z = x/rms(x),z/rms(z)
    scalar = align(x,z)
    line,turns = ramp(x,z)
    local = align(line.reshape(-1,64),z.reshape(-1,64)).view_as(z)
    def gap(u):
        return (u-z).abs().square().mean(-1)
    return torch.stack((gap(scalar),gap(line),gap(local),turns.abs()),1)


def source_stats(side):
    ids = parent.physical(side)
    result = []
    for j in range(16):
        d = bank.source(side,j,ids)["data"]
        x = d["y"][3600:]
        if len(x)!=300:
            raise ValueError("Missing source clean waveforms")
        records = []
        for ix in torch.arange(3600).split(60):
            records.append(statistics(x[(ix%1800)//6],d["final"][ix]))
        result.append(torch.cat(records).reshape(2,300,6,4))
    scores = torch.cat(result,1).reshape(-1,6,4)
    if scores.shape!=(9600,6,4) or not scores.isfinite().all():
        raise ValueError("Missing source pairs")
    return {"side":side,"n":scores.numel()//4,"stats":["constant","ramp","local64","abs_turns"],
            "per_scene":scores.mean(0).tolist(),"mean":scores.mean((0,1)).tolist(),
            "median_turns":float(scores[:,:,3].median()),"q90_turns":float(scores[:,:,3].quantile(.9))}


if __name__=="__main__":
    torch.set_num_threads(2)
    side = sys.argv[1]
    if side=="wisig":
        import rx_run
        rx_run.bind()
    print(json.dumps(source_stats(side)))
