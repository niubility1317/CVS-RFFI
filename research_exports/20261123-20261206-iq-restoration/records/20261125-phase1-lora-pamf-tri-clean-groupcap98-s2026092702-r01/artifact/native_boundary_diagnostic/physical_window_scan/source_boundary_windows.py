from pathlib import Path
import json
import sys
import numpy as np
from threadpoolctl import threadpool_limits

source,cache,com,out=map(Path,sys.argv[1:])
contract=json.loads((source/'contract.json').read_text(encoding='utf-8'))
w0=np.arange(1024,dtype=np.float64)*1e-6
t=np.arange(384,dtype=np.float64)/384000+12e-6
def ref(t):
    return np.exp(2j*np.pi*125000*(t**2/(2*.001024)-t/2)).astype(np.complex64)
full_ref,core_ref=ref(w0),ref(t)
widths=(6,8,12,16,24,32,48)

def unit(z):
    return z/np.abs(z).clip(1e-8)

def feat(x,iq):
    core=(iq[:,:,0,:384]+1j*iq[:,:,1,:384])*core_ref.conj()
    coresteps=unit(core[...,1:]*core[...,:-1].conj())
    corr=np.exp(-1j*np.angle(coresteps[...,24:-24].mean(-1))*.384)
    z=x.reshape(len(x),8,1024)*full_ref.conj()
    step=unit(z[...,1:]*z[...,:-1].conj())*corr[...,None]
    curvature=step[...,1:]*step[...,:-1].conj()
    prev=z[:,:-1,-1]
    nex=z[:,1:,0]
    transition=unit(nex*prev.conj())*corr[:,:-1]
    gain=np.log(np.abs(nex).clip(1e-7))-np.log(np.abs(prev).clip(1e-7))
    cross=np.concatenate((transition.real,transition.imag,gain),axis=1)
    result={}
    for width in widths:
        e=np.concatenate((step[...,:width-1].imag,step[...,1-width:].imag),axis=-1).reshape(len(x),-1)
        result[f'phase_{width}']=np.concatenate((e,cross),axis=1)
        if width in (12,24,32):
            c=np.concatenate((curvature[...,:width-2].imag,curvature[...,2-width:].imag),axis=-1).reshape(len(x),-1)
            result[f'curvature_{width}']=np.concatenate((c,cross),axis=1)
            result[f'phase_curvature_{width}']=np.concatenate((e,c,cross),axis=1)
    return result

def load(role):
    x=np.load(source/f'{role}_packets.npy',mmap_mode='r',allow_pickle=False)
    iq=np.load(cache/f'{role}.npy',mmap_mode='r',allow_pickle=False)
    with np.load(source/f'{role}_metadata.npz',allow_pickle=False) as m:
        if m['ids'].tolist()!=contract['role_ids'][role]:
            raise ValueError('Unmatched role order')
        y,r=m['y'],m['rx_i']
    blocks=[feat(x[i:i+64],iq[i:i+64]) for i in range(0,len(y),64)]
    return {k:np.concatenate([b[k] for b in blocks]).astype(np.float32) for k in blocks[0]},y,r

a,y,r=load('L_s')
b,t,u=load('V')
with np.load(com/'source_predictions.npz',allow_pickle=False) as q:
    hard=np.logical_and.reduce([q[k]!=t for k in q.files])
d={}
with threadpool_limits(limits=3):
    for m in a:
        scale=a[m].std(0).clip(1e-5)
        x=(a[m]/scale).clip(-100,100)
        z=(b[m]/scale).clip(-100,100)
        norm=(x*x).sum(1)
        hit=[]
        for i in range(0,len(t),384):
            j=slice(i,i+384)
            dist=norm[None,:]-2*(z[j]@x.T)
            dist[u[j,None]==r[None,:]]=np.inf
            hit.extend(y[dist.argmin(1)]==t[j])
        hit=np.asarray(hit)
        d[m]={'correct':int(hit.sum()),'n':len(hit),'hard':int((hard&hit).sum()),
              'by_source_rx':[int(hit[u==i].sum()) for i in range(5)]}
        print(m,d[m],flush=True)
(out/'source_boundary_windows.json').write_text(json.dumps(d,indent=2)+'\n',encoding='utf-8')
