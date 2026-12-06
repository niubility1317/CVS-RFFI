from pathlib import Path
import json
import numpy as np
from scipy.fft import fft,fftshift
from threadpoolctl import threadpool_limits
root=Path(r'project:/local_artifacts')
d=root/'20261125-phase1-lora-pamf-tri-clean-robust98-m4-r01'
cache=root/'20261125-phase1-lora-pamf-tri-clean-full8-m2-r01/local-r01/clean_cache/384-all8'
source=root/'lora_packet_pilot_20261122/full_v1/data/source'
t=(np.arange(384)/384000+12e-6)
ref=np.exp(2j*np.pi*125000*(t*t/(2*.001024)-t/2)).astype(np.complex64)
w=np.hanning(48).astype(np.float32)
def extract(a):
    x=a[:,:,0]+1j*a[:,:,1]
    output={}
    for k,z in (('raw',x),('dechirped',x*ref.conj())):
        windows=np.lib.stride_tricks.sliding_window_view(z,48,axis=-1)[...,::24,:]
        spec=fftshift(fft(windows*w,axis=-1),axes=-1)[...,14:34]
        log=np.log((np.abs(spec)**2/48).clip(1e-5))
        ratio=np.diff(log,axis=-2).clip(-9,9)
        prior=ratio[:,1:-1].mean(1)
        output[k+'_adjacent']=prior.reshape(len(x),-1)
        output[k+'_first']=((ratio[:,0]-prior).reshape(len(x),-1))
        output[k+'_last']=((ratio[:,-1]-prior).reshape(len(x),-1))
    return output
roles={}
for role in ('L_s','V'):
    iq=np.load(cache/f'{role}.npy',mmap_mode='r',allow_pickle=False)
    with np.load(source/f'{role}_metadata.npz',allow_pickle=False) as m:
        y,rx=m['y'],m['rx_i']
    parts=[extract(iq[j:j+48]) for j in range(0,len(y),48)]
    roles[role]=({k:np.concatenate([s[k] for s in parts]).astype(np.float32) for k in parts[0]},y,rx)
a,y,rx=roles['L_s'];b,vy,vr=roles['V']
out={}
for n in a:
    scale=a[n].std(0).clip(1e-3)
    l=(a[n]/scale).clip(-15,15)
    r=(b[n]/scale).clip(-15,15)
    base=(l*l).sum(1)
    same=[];other=[]
    with threadpool_limits(limits=3):
        for i in range(0,len(vy),384):
            dists=base[None,:]-2*(r[i:i+384]@l.T)
            match=vr[i:i+384,None]==rx[None,:]
            same.extend(y[np.where(match,dists,np.inf).argmin(1)])
            other.extend(y[np.where(~match,dists,np.inf).argmin(1)])
    out[n]={'same_rx':float(np.mean(np.asarray(same)==vy)),'other_rx':float(np.mean(np.asarray(other)==vy))}
    print(n,[round(100*v,2) for v in out[n].values()],flush=True)
(d/'source_raw_stft_ratio_diagnostic.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
