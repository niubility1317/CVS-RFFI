"""Post-fit source audit. The exact spectral support is for diagnosis only."""
import json
import sys
import torch
import bindings as b
import sample_field_run as s
from sample_field import Field,rms
from iq_inverse import power


def band(z):
    # Smallest set of Fourier bins with at least 99 percent of signal power.
    energy=power(torch.fft.fft(z,norm="ortho"))
    rank,indices=energy.sort(1,descending=True)
    mask=rank.cumsum(1)-rank<.99*rank.sum(1,True)
    return torch.zeros_like(mask).scatter_(1,indices,mask)


def read_model(side,key):
    folder=b.RUNS/s.RUN/side/key
    frozen=b.read(folder/"frozen.json")
    if any(frozen.get(a)!=v for a,v in s.metadata(side,key).items()):
        raise ValueError("Wrong calibration head")
    state=torch.load(str(folder/"final.pt"),map_location="cpu",mmap=True,weights_only=True)
    net=Field(key)
    net.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith("head.")},strict=True)
    return net.eval().requires_grad_(False).cuda()


@torch.no_grad()
def study(side):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    banks,_=s.read_bank(side)
    models={key:read_model(side,key) for key in s.ARMS[::3]}
    records={key:[] for key in models}
    for data in banks:
        for ix in torch.arange(10000).split(100):
            args,labels=s.batch(data,ix)
            y,z,c,x=args
            rx,n=labels[3:5]
            rows=torch.arange(len(y),device=y.device)
            signal=y/rms(y)-n
            m=band(signal)
            condition=data[-2][ix,3].cuda()
            noise=power(torch.fft.fft(n,norm="ortho"))
            def sums(energy):
                return [(energy*m).sum(1),(energy*(~m)).sum(1)]
            for key,model in models.items():
                out=model(*args)[3][rx,rows]
                error=power(torch.fft.fft(out-n,norm="ortho"))
                records[key].append(torch.stack([condition,m.float().mean(1),*sums(noise),*sums(error)],1).cpu())
    result=[]
    for key,parts in records.items():
        obs=torch.cat(parts).double()
        scene=obs[:,0]
        for label,idx in (("all",scene>=0),("low_suburban",scene==2),("low_urban",scene==5),("clean",scene<0)):
            _,count,ni,no,ei,eo=obs[idx].sum(0).tolist()
            total=int(idx.sum())
            row=dict(side=side,model=key,scene=label,n=total,band_share=count/total,
                     noise_in=ni,noise_out=no,error_in=ei,error_out=eo,
                     nmse=(ei+eo)/(ni+no) if ni+no else None,in_nmse=ei/ni if ni else None,
                     out_nmse=eo/no if no else None,edit_rms=((ei+eo)/total/b.N[side])**.5)
            if label=="all":
                saved=b.read(b.RUNS/s.RUN/side/key/"receiver.json")[label]
                if abs(row["nmse"]-saved["noise_nmse"])>1.e-5:
                    raise ValueError("Mismatch with original held-fold summary")
            result.append(row)
    print(json.dumps(result))


if __name__=="__main__":
    s.policy()
    if sys.argv[1] not in b.SIDES:
        raise ValueError("Invalid source side")
    study(sys.argv[1])
