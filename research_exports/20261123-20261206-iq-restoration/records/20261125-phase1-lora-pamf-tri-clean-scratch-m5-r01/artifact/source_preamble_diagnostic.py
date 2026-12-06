from pathlib import Path
import json
import numpy as np
from scipy.fft import fft, fftshift
from threadpoolctl import threadpool_limits
p=Path(r'project:/local_artifacts')
a=p/'lora_packet_pilot_20261122/full_v1/data/source'
dest=p/'20261125-phase1-lora-pamf-tri-clean-scratch-m5-r01/source_preamble_aperture_neighbors.json'
t=np.arange(1000)/1e6+12e-6
ref=np.exp(2j*np.pi*125000*(t*t/(2*.001024)-t/2)).astype(np.complex64)
index=np.arange(1000,dtype=np.float32)
win=np.hanning(len(t)).astype(np.float32)
def batch(raw):
    z=raw.reshape(-1,8,1024)[:,:,12:1012]
    power=np.mean(np.abs(z)**2,-1,keepdims=True)
    w=z*ref.conj()/np.sqrt(power)
    m=np.abs(fft(w,n=4096,axis=-1)).argmax(-1)
    m=(m+2048)%4096-2048
    f=m[...,None]*np.float32(2*np.pi/4096)
    b=w*np.exp(-np.complex64(1j)*f*index)
    slope=np.angle(np.mean(b[...,96:]*b[...,:-96].conj(),-1,keepdims=True)).clip(-.08,.08)/96
    b=b*np.exp(-np.complex64(1j)*slope*index)
    tone=b.mean(-1,keepdims=True)
    b=b*tone.conj()/np.abs(tone).clip(1e-5)
    res=b-b.mean(-1,keepdims=True)
    sp=np.abs(fftshift(fft(res*win,axis=-1),axes=-1))[...,300:700]**2/len(t)
    log=np.log(sp.reshape(len(z),8,40,10).mean(-1).clip(1e-10))
    amp=np.abs(z)/np.sqrt(power)
    ramp=np.log(np.mean((amp-1)**2,-1).clip(1e-9))
    phase=np.log(np.mean(res.imag**2,-1).clip(1e-9))
    tone_hz=(f+slope)[...,0]*(1e6/(2*np.pi))
    coh=np.log(np.mean(np.abs(res)**2,-1).clip(1e-9))
    signature=np.concatenate((log,np.stack((ramp,phase,coh),-1)),axis=-1)
    delta=(tone_hz-np.median(tone_hz,axis=1,keepdims=True))
    return signature.astype(np.float32),tone_hz.astype(np.float32),delta.astype(np.float32)
result={}
all_roles={}
for role in ('L_s','V'):
    with np.load(a/f'{role}_metadata.npz',allow_pickle=False) as m:
        y,rx=m['y'],m['rx_i']
    raw=np.load(a/f'{role}_packets.npy',allow_pickle=False,mmap_mode='r')
    x,fo,d=[np.concatenate(k) for k in zip(*(batch(raw[i:i+48]) for i in range(0,len(raw),48)),strict=True)]
    controls={'chirp1':x[:,0],'chirp_last':x[:,-1], 'inner6':x[:,1:7].mean(1), 'all8':x.mean(1),
              'first_minus_inner':x[:,0]-x[:,1:7].mean(1),'last_minus_inner':x[:,-1]-x[:,1:7].mean(1),
              'relative_tone':d,'absolute_tone':fo.mean(1,keepdims=True)}
    all_roles[role]=(controls,y,rx)
l,ly,lr=all_roles['L_s']; v,vy,vr=all_roles['V']
def eval_pair(train,val):
    m=train.mean(0)
    sd=np.maximum(train.std(0),1e-5)
    x=((train-m)/sd).clip(-8,8)
    y=((val-m)/sd).clip(-8,8)
    power=np.sum(x*x,axis=1)
    matched=[]; held=[]
    with threadpool_limits(limits=3):
        for k in range(0,len(y),512):
            test=y[k:k+512]
            rd=vr[k:k+512,None]==lr[None,:]
            dist=power[None,:]-2*(test@x.T)
            matched.extend(ly[np.where(rd,dist,np.inf).argmin(1)])
            held.extend(ly[np.where(~rd,dist,np.inf).argmin(1)])
    return {k:{'accuracy':float(np.mean(z==vy)),'by_tx':{str(i+31):float(np.mean((z==vy)[vy==i])) for i in range(10)}} for k,z in [('same_rx',np.asarray(matched)),('cross_rx',np.asarray(held))]}
for name in l:
    result[name]=eval_pair(l[name],v[name])
    print(name, [round(100*result[name][k]['accuracy'],2) for k in ('same_rx','cross_rx')],flush=True)
dest.write_text(json.dumps({'roles':{'L_s':len(ly),'V':len(vy)},'U_truth_reads':0,'target_reads':0,'n_neighbors':1,'results':result},indent=2)+'\n',encoding='utf8')
