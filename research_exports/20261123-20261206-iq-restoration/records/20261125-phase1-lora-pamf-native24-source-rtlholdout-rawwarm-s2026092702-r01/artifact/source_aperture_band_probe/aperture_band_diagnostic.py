import json
import sys
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

source, out = map(Path, sys.argv[1:])
contract=json.loads((source/'contract.json').read_text(encoding='utf-8'))
assert contract['protocol']=='lora_full_packets_v1'
source_rx=('b200_1','b200_mini_1','b210_1','pluto_1','rtl_1')
freq=np.fft.fftshift(np.fft.fftfreq(1024,1e-6))/1000
window=np.hanning(1000)
freq_edges=np.array([-256,-240,-224,-208,-192,-176,-160,-144,-128,-112,-96,-80,-64,-48,-32,-16,0,
                      16,32,48,64,80,96,112,128,144,160,176,192,208,224,240,256])
width=len(freq_edges)-1
masks=(freq[None,:]>=freq_edges[:-1,None])&(freq[None,:]<freq_edges[1:,None])
center=(freq_edges[:-1]+freq_edges[1:])/2
bands={'inband':abs(center)<80,'flank':(abs(center)>=80)&(abs(center)<192),
       'added_512':abs(center)>=192,'retained_384':abs(center)<192,
       'entire_512':np.ones(width,dtype=bool)}
physical=(abs(freq)<80,(abs(freq)>=80)&(abs(freq)<192),(abs(freq)>=192)&(abs(freq)<256),abs(freq)>=256)

def spectral(raw):
    z=raw.reshape(len(raw),8,1024)[...,12:1012]
    fft=np.fft.fftshift(np.fft.fft(z*window,n=1024,axis=-1),axes=-1)
    p=(fft.real**2+fft.imag**2).mean(1)
    reference=p[:,physical[0]].sum(1,keepdims=True).clip(1e-14)
    r=p/reference
    logp=np.log(r@masks.T+1e-12).astype(np.float32)
    four=np.stack([r[:,a].sum(axis=1) for a in physical],axis=1)
    return logp,four

def role(key,n):
    raw=np.load(source/f'{key}_packets.npy',mmap_mode='r',allow_pickle=False)
    with np.load(source/f'{key}_metadata.npz',allow_pickle=False) as m:
        if m['ids'].tolist()!=contract['role_ids'][key] or len(m['y'])!=n:
            raise ValueError('Unexpected role membership or counts')
        y,rx=m['y'],m['rx_i']
    chunks=[spectral(raw[i:i+72]) for i in range(0,n,72)]
    return np.concatenate([v[0] for v in chunks]),np.concatenate([v[1] for v in chunks]),y,rx

a,f,y,r=role('L_s',2800)
b,g,t,s=role('V',12000)
reported={}
with threadpool_limits(limits=3):
    for name,mask in bands.items():
        std=a[:,mask].std(0).clip(1e-5)
        x=(a[:,mask]-a[:,mask].mean(0))/std
        z=(b[:,mask]-a[:,mask].mean(0))/std
        norm=(x*x).sum(1)
        hit=[]
        for i in range(0,len(z),384):
            sl=slice(i,i+384)
            d=norm[None,:]-2*(z[sl]@x.T)
            d[s[sl,None]==r[None,:]]=np.inf
            hit.extend(y[d.argmin(1)]==t[sl])
        pred=np.asarray(hit)
        reported[name]={'matched':int(pred.sum()),'by_rx':{n:int((pred&(s==j)).sum()) for j,n in enumerate(source_rx)}}
        print(name,reported[name],flush=True)
def relative_db(cube):
    return (10*np.log10(np.median(cube,axis=0).clip(1e-14))).tolist()
outcome={'status':'VERIFIED','n_source_L':len(y),'n_source_V':len(t),'target_reads':0,
         'bands_khz':['|f|<80','80<=|f|<192','192<=|f|<256','|f|>=256'],
         'relative_power_medians_db':{n:relative_db(g[s==j]) for j,n in enumerate(source_rx)},
         'cross_receiver_nearest':reported}
(out/'source_apertures_band_probe.json').write_text(json.dumps(outcome,indent=2)+chr(10),encoding='utf8')
