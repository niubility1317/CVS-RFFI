from pathlib import Path
import json
import sys
import numpy as np
from threadpoolctl import threadpool_limits

source,out=map(Path,sys.argv[1:])
contract=json.loads((source/'contract.json').read_text(encoding='utf-8'))
t=np.arange(1024,dtype=np.float64)*1e-6
reference=np.exp(2j*np.pi*125000*(t**2/(2*.001024)-t/2)).astype(np.complex64)

def normalize(features):
    return features.reshape(len(features),-1)

def extract(x):
    z=x.reshape(-1,8,1024)
    amplitude=np.abs(z)
    scale=amplitude[:,:,64:-64].mean(-1,keepdims=True).clip(1e-7)
    db=np.log((amplitude/scale).clip(1e-4))
    w=z*reference.conj()
    step=w[:,:,1:]*w[:,:,:-1].conj()
    step=step/np.abs(step).clip(1e-9)
    mean_step=step[:,:,64:-64].mean(-1,keepdims=True)
    mean_step=mean_step/np.abs(mean_step).clip(1e-6)
    rel=step*mean_step.conj()
    angle=np.angle(mean_step)
    aligned=w*np.exp(-1j*angle*np.arange(1024,dtype=np.float32))
    gain=aligned[:,:,64:-64].mean(-1)
    phase=gain/np.abs(gain).clip(1e-6)
    curvature=phase[:,2:]*phase[:,:-2]*phase[:,1:-1].conj()**2
    res=np.log((np.abs(aligned[:,:,64:-64]-gain[:,:,None])**2).mean(-1).clip(1e-8)/np.abs(gain).clip(1e-5)**2)
    relative_gain=np.log(np.abs(gain).clip(1e-5))
    def center(a):
        return a-a[:,1:-1].mean(1,keepdims=True)
    physical=np.concatenate((curvature.real,curvature.imag,center(relative_gain),
                              center(angle[:,:,0]*1e4),center(res)),axis=1)
    def window(starts, ends):
        i,j=starts
        s,e=ends
        amplitude_pair=np.concatenate((db[:,:,i:j],db[:,:,s:e]),axis=-1)
        phase_pair=np.concatenate((rel[:,:,i:j-1].imag,rel[:,:,s:e-1].imag),axis=-1)
        return normalize(amplitude_pair),normalize(phase_pair)
    bamp,bphase=window((0,12),(1012,1024))
    camp,cphase=window((244,256),(768,780))
    junction=w[:,1:,0]*w[:,:-1,-1].conj()
    junction=junction/np.abs(junction).clip(1e-8)
    junction=junction*mean_step[:,:-1,0].conj()
    jumps=np.concatenate((junction.real,junction.imag,db[:,1:,0]-db[:,:-1,-1]),axis=1)
    return {'native_boundary':np.concatenate((bamp,bphase,jumps),axis=1),
            'native_boundary_amplitude':bamp,'native_boundary_phase':np.concatenate((bphase,jumps),axis=1),
            'matched_interior':np.concatenate((camp,cphase),axis=1),
            'packet_physical':physical,
            'physical_plus_boundary':np.concatenate((physical,bamp,bphase,jumps),axis=1),
            'physical_plus_matched_interior':np.concatenate((physical,camp,cphase),axis=1)}

def load(role):
    x=np.load(source/f'{role}_packets.npy',mmap_mode='r',allow_pickle=False)
    with np.load(source/f'{role}_metadata.npz',allow_pickle=False) as m:
        if m['ids'].tolist()!=contract['role_ids'][role]:
            raise ValueError('Source row ids differ from the fixed contract')
        y,rx=m['y'],m['rx_i']
    items=[extract(x[i:i+64]) for i in range(0,len(x),64)]
    a={k:np.concatenate([x[k] for x in items]).astype(np.float32) for k in items[0]}
    print(role,len(y),{k:x.shape[1] for k,x in a.items()},flush=True)
    return a,y,rx

a,y,r=load('L_s')
b,t,u=load('V')
result={}
with threadpool_limits(limits=3):
    for k in a:
        scale=a[k].std(0).clip(1e-5)
        x=(a[k]/scale).clip(-100,100)
        z=(b[k]/scale).clip(-100,100)
        l2=(x*x).sum(1)
        hit=[]
        for i in range(0,len(z),384):
            ii=slice(i,i+384)
            dist=l2[None,:]-2*(z[ii]@x.T)
            dist[u[ii,None]==r[None,:]]=np.inf
            hit.extend(y[dist.argmin(1)]==t[ii])
        hit=np.asarray(hit)
        result[k]={'correct':int(hit.sum()),'n':len(hit),
                   'by_source_rx':[float(hit[u==r].mean()) for r in range(5)],
                   'by_tx':{str(31+j):float(hit[t==j].mean()) for j in range(10)}}
        print(k,int(hit.sum()),result[k]['by_source_rx'],flush=True)
(out/'source_boundary_distance.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
