import json
from pathlib import Path
import numpy as np
from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main.full_packet_views import source_contract, source_role
from experiments.pamf_lora_main.channel_blind_source import partition
from experiments.pamf_lora_main.data import SOURCE, VIEWS

project=Path.cwd().parent.parent
cache=project/'runs/20261127-phase1-lora-w24-native-practical-supervision-s2026112991-r01/source_practical'
proof=read(cache/'complete.json')
assert proof['status']=='SOURCE_TRACE_FROZEN' and proof['data_role']=='U_s'
assert all(proof[k]==0 for k in ('F_reads','TX_reads','V_reads','target_reads'))
source=Path(proof['source_root'])
raw,rx,ids,_=source_role(source,source_contract(source),'U_s')
_,_,held=partition(rx,fit=4000)
assert len(held)==500 and len(np.unique(ids[held]))==500
pairs=np.load(cache/'pairs.npy',mmap_mode='r',allow_pickle=False)
assert pairs.shape==(len(raw),2,8192) and pairs.dtype==np.complex64
scene=np.empty(len(raw),dtype=np.uint8)
rng=np.random.default_rng(proof['seed'])
for receiver in SOURCE:
    chosen=np.flatnonzero(rx==receiver)
    scene[chosen]=rng.permutation(np.arange(len(chosen))%6)
assert np.bincount(scene,minlength=6).tolist()==[proof['scenes'][name] for name in VIEWS[1:]]

d=np.arange(-32,33)
t=np.arange(1024)
fit=(np.asarray([1,3,5])[:,None]*1024+t)
check=(np.asarray([2,4,6])[:,None]*1024+t)
aperture_check=check[:,320:704]

def coherence(clean,z,idx,delay):
    x=clean[idx][None,:,:]
    shifted=z[idx[None,:,:]+np.asarray(delay)[:,None,None]]
    product=x.conj()*shifted
    # One slope per delay, estimated from the adjacent phase of the coherent product.
    slopes=np.angle((product[...,1:]*product[...,:-1].conj()).sum(axis=(-1,-2)))
    return scores(x,shifted,slopes),slopes

def scores(x,z,slopes):
    phase=np.exp(-1j*slopes[:,None,None]*np.arange(x.shape[-1],dtype=np.float32))
    corr=np.abs((x.conj()*z*phase).sum(axis=-1))**2
    denom=np.maximum((np.abs(x)**2).sum(-1)*(np.abs(z)**2).sum(-1),1e-16)
    return (corr/denom).mean(-1)

def assess(clean,observed,signal):
    quality,slope=coherence(clean,signal,fit,d)
    j=int(np.argmax(quality))
    zero=len(d)//2
    shifts=d[[zero,j]]
    frac=slope[[zero,j]]
    def held(z,index):
        value=scores(clean[index][None,:,:],z[index[None,:,:]+shifts[:,None,None]],frac)
        return value.tolist()
    wave=held(signal,check)
    raw_values=held(observed,check)
    center=held(signal,aperture_check)
    return [int(shifts[1]),float(frac[0]*1e6/(2*np.pi)),*wave,*raw_values,*center]

result=[]
for f,i in enumerate(held,1):
    x=raw[i]
    y,s=pairs[i]
    result.append(assess(x,y,s))
    if f%100==0:
        print('ALIGNED_U_PAIRS',f,flush=True)
a=np.asarray(result)
assert np.isfinite(a).all()
def summary(b):
    lag=b[:,0]
    def delta(start): 
        z=b[:,start+1]-b[:,start]
        return dict(zero=round(float(np.median(b[:,start])),6),selected=round(float(np.median(b[:,start+1])),6),delta=round(float(np.median(z)),6),gt_0p01=int((z>.01).sum()),lt_minus_0p01=int((z<-.01).sum()))
    return dict(n=len(lag),median_lag=float(np.median(lag)),within_one=int((np.abs(lag)<=1).sum()),
                 at_bound=int((np.abs(lag)==32).sum()),histogram={str(int(k)):int((lag==k).sum()) for k in np.unique(lag)},
                 median_abs_slope_hz=float(np.median(np.abs(b[:,1]))),
                 signal_check_full=delta(2),received_check_full=delta(4),signal_check_center=delta(6))
out={name:summary(a[scene[held]==i]) for i,name in enumerate(VIEWS[1:])}
out['all']=summary(a)
print('ANALYSIS '+json.dumps(out,sort_keys=True),flush=True)

