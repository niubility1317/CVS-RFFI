from pathlib import Path
import json
import sys
import numpy as np
from scipy.fft import fft
from scipy.spatial.distance import cdist

source,out=map(Path,sys.argv[1:])
contract=json.loads((source/'contract.json').read_text(encoding='utf-8'))
# Central physical 1 ms, equal to the aperture of the existing clean input.
starts=np.arange(8)*1024+12
ticks=np.arange(1000)
freq=np.fft.fftfreq(len(ticks),1e-6)/1000
apodize=np.hanning(len(ticks)).astype(np.float32)
bands={'inband':((0,20),(20,40),(40,62)),
       'shoulder':((64,75),(75,95),(95,120),(120,160),(160,185)),
       'outside384':((200,240),(240,300),(300,360),(360,430),(430,490))}
masks={k:[(freq>=a)&(freq<b) for a,b in limits]+
           [(freq<0)&(-freq>=a)&(-freq<b) for a,b in limits] for k,limits in bands.items()}

def run(role):
    x=np.load(source/f'{role}_packets.npy',mmap_mode='r',allow_pickle=False)
    with np.load(source/f'{role}_metadata.npz',allow_pickle=False) as meta:
        if meta['ids'].tolist()!=contract['role_ids'][role]:
            raise ValueError('Source ids differ from the fixed role')
        y,rx=meta['y'],meta['rx_i']
    groups={k:[] for k in masks}
    levels={k:[] for k in masks}
    for start in range(0,len(x),64):
        z=x[start:start+64][:,starts[:,None]+ticks]
        power=abs(fft(z*apodize,axis=-1,workers=2))**2
        total=power.sum(-1,keepdims=True).clip(1e-12)
        for k,m in masks.items():
            power_bands=np.stack([power[:,:,sel].sum(-1) for sel in m],axis=-1)
            ratio=np.log((power_bands/total).clip(1e-12))
            middle=ratio[:,1:-1].mean(1)
            groups[k].append(np.concatenate((middle,ratio[:,0]-middle,ratio[:,-1]-middle,
                                             ratio[:,1:-1].std(1)),axis=1))
            levels[k].append(10*np.log10((power_bands.sum(-1)/total[:,:,0]).clip(1e-12)).mean(1))
    return ({k:np.concatenate(v) for k,v in groups.items()}, y,rx,
            {k:np.concatenate(v) for k,v in levels.items()})

left,y,rx,_=run('L_s')
right,yt,rxt,levels=run('V')
left['all']=np.concatenate([left[k] for k in masks],axis=1)
right['all']=np.concatenate([right[k] for k in masks],axis=1)
records={}
for name in left:
    scale=np.maximum(left[name].std(0),.05)
    a=left[name]/scale
    b=right[name]/scale
    agreement=[]
    for i in range(0,len(yt),384):
        ii=slice(i,i+384)
        d=cdist(b[ii],a,'sqeuclidean')
        d[rxt[ii,None]==rx[None,:]]=np.inf
        agreement.append(y[d.argmin(1)]==yt[ii])
    match=np.concatenate(agreement)
    records[name]={'n':len(match),'match':float(match.mean()),
        'by_source_rx':[float(match[rxt==r].mean()) for r in range(5)],
        'median_energy_db_by_rx':None if name=='all' else [float(np.median(levels[name][rxt==r])) for r in range(5)]}
    print(name,records[name],flush=True)
(out/'source_spectrum_distances.json').write_text(json.dumps(records,indent=2)+'\n',encoding='utf-8')
