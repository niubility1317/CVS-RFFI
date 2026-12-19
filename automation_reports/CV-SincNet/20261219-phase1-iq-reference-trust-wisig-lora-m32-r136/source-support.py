"""Measure support for the frozen clean output on the original training U. No identity labels."""
import sys,os,json
import torch
from pathlib import Path
sys.path.insert(0,sys.argv[1])
import reference_trust_run as r
b=r.b
rows=[]
torch.set_num_threads(2)
for side in ['lora','wisig']:
    if side=='wisig':
        import rx_run
        rx_run.bind()
    chunks=[]
    for i in range(8):
        q=torch.load(str(b.RUNS/r.RUN/side/f"shard{i}.pt"),map_location='cpu',weights_only=True,mmap=True)
        assert q["index"]==i and q["meta"]==r.metadata(side,r.ARMS[0])
        logits,mixed,confidence,cross,hard,info=q["data"]
        ids,_,code,scene=info.unbind(1)
        order=(ids*37+code).argsort().reshape(-1,37)
        clean=hard[order[:,-1]].argmax(1)
        scenes=scene[order[:,:18]]
        # First stored channel per scene, original draw only; each packet contributes once.
        which=torch.stack([(scenes==j).long().argmax(1) for j in range(6)],1)
        take=order.gather(1,which)
        assert (scene[take]==torch.arange(6)[None]).all()
        matched=(logits[take,0].argmax(2)==clean[:,None]).sum(1)
        changed=(mixed[order[:,:36]].argmax(2)!=clean[:,None]).any(1)
        chunks.append(torch.stack((matched,changed.long()),1))
    data=torch.cat(chunks)
    assert data.shape==(1200,2)
    for j in range(7):
        z=data[data[:,0]==j]
        rows.append(dict(side=side,support=j,n=len(z),ever_changed=int(z[:,1].sum())))
print(json.dumps(rows))
