from pathlib import Path
from experiments.osr.frame_margin import State
import json, numpy as np,time
import sys
root=Path(sys.argv[1])
rows=[]
for domain,receivers,stage in [('lora',[0,2],8),('wisig',[1,3],4)]:
    for rx in receivers:
        folder=root/domain/str(rx)
        s=State.load(folder/('state-%d.npz'%stage))
        with np.load(folder/'batch-2.npz',allow_pickle=False) as f:iq=f['iq'].reshape(10,s.length)
        s.verify_one(iq[0])
        times=[[],[]]
        for j in range(40):
            result=[]
            for mode in ((0,1) if j%2 else (1,0)):
                if mode==0:
                    s.__dict__.pop('centers',None)
                else:
                    _=s.centers
                t=time.perf_counter()
                result.append(s.verify_one(iq[j%10]))
                times[mode].append(1000*(time.perf_counter()-t))
            assert result[0]==result[1]
        rows.append(dict(dataset=domain,rx=rx,stage=stage,n=len(times[0]),center_bytes=s.centers.nbytes,
                   uncached_ms=np.median(times[0]),cached_ms=np.median(times[1]),uncached_p95=np.quantile(times[0],.95),
                   cached_p95=np.quantile(times[1],.95),ratio=np.median(times[0])/np.median(times[1])))
print(json.dumps(rows))
