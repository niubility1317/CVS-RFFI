from pathlib import Path
import json
import numpy as np
from scipy.fft import fft
from threadpoolctl import threadpool_limits
root=Path(r'project:/local_artifacts')
run=root/'20261125-phase1-lora-pamf-tri-clean-robust98-m4-r01'
cache=root/'20261125-phase1-lora-pamf-tri-clean-full8-m2-r01/local-r01/clean_cache/384-all8'
source=root/'lora_packet_pilot_20261122/full_v1/data/source'
t=np.arange(384,dtype=np.float32)
t_s=t/384000+12e-6
original=(np.exp(2j*np.pi*125000*(t_s**2/(2*.001024)-t_s/2))).astype(np.complex64)
def readout(q):
    x=q[:,:,0]+1j*q[:,:,1]
    w=x*original.conj()
    index=np.abs(fft(w,n=3072,axis=-1)).argmax(-1)
    index=(index+1536)%3072-1536
    w=w*np.exp((-2j*np.pi/3072)*index[...,None]*t)
    lag=36
    slope=np.angle((w[...,lag:]*w[...,:-lag].conj()).mean(-1))/lag
    slope=slope.clip(-np.pi/3072,np.pi/3072)
    w=w*np.exp(-1j*slope[...,None]*t)
    g=w.mean(-1)
    phase=g/np.abs(g).clip(1.e-6)
    edge=phase[:,2:]*phase[:,:-2]*phase[:,1:-1].conj()**2
    db=np.log(np.abs(g).clip(1e-6))
    shift_db=db-db[:,1:-1].mean(1,keepdims=True)
    hz=index*125+slope*(384000/(2*np.pi))
    hz=hz-hz[:,1:-1].mean(1,keepdims=True)
    res=w/w.mean(-1,keepdims=True)-1.
    energy=np.log(np.mean(np.abs(res)**2,axis=-1).clip(1.e-7))
    res_delta=energy-energy[:,1:-1].mean(1,keepdims=True)
    return {'curvature':np.concatenate((edge.real,edge.imag),axis=1),
            'amplitude':shift_db,'tone':hz,'residual_energy':res_delta,
            'combined':np.concatenate((edge.real,edge.imag,shift_db,hz,res_delta),axis=1)}
data={}
for r in ('L_s','V'):
    ds=np.load(cache/f'{r}.npy',mmap_mode='r',allow_pickle=False)
    with np.load(source/f'{r}_metadata.npz',allow_pickle=False) as m:
        y,rx=m['y'],m['rx_i']
    pieces=[readout(ds[i:i+32]) for i in range(0,len(ds),32)]
    cols={k:np.concatenate([p[k] for p in pieces]).astype(np.float32) for k in pieces[0]}
    data[r]=(cols,y,rx)
    print('SOURCE',r,len(ds),flush=True)
left,y,r=data['L_s']; right,v,u=data['V']
out={}
for name in left:
    scale=np.maximum(left[name].std(0),1.e-6)
    a=(left[name]/scale).clip(-1.e3,1.e3)
    b=(right[name]/scale).clip(-1.e3,1.e3)
    base=(a*a).sum(1)
    result={k:[] for k in ('same_RX','other_RX')}
    with threadpool_limits(limits=3):
        for i in range(0,len(v),384):
            d=base[None,:]-2*(b[i:i+384]@a.T)
            matching=u[i:i+384,None]==r[None,:]
            result['same_RX'].extend(y[np.where(matching,d,np.inf).argmin(1)])
            result['other_RX'].extend(y[np.where(~matching,d,np.inf).argmin(1)])
    out[name]={k:{'accuracy':float(np.mean(np.asarray(p)==v)),
                  'by_rx':[float(np.mean((np.asarray(p)==v)[u==d])) for d in range(5)],
                  'by_tx':[float(np.mean((np.asarray(p)==v)[v==d])) for d in range(10)]} for k,p in result.items()}
    print(name,[round(100*out[name][k]['accuracy'],2) for k in result],flush=True)
(run/'physical_phase_source_diagnostic.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8')
