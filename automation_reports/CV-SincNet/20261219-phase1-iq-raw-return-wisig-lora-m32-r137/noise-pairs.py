"""Training-only comparisons on fixed same-channel noise pairs. No target, no fresh draws."""
import sys,json
from pathlib import Path
import torch
torch.set_num_threads(2)
release,run=map(Path,sys.argv[1:3])
sys.path.insert(0,str(release))
import raw_return_run as r

out=[]
for side in ("wisig","lora"):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    pieces=[]
    for i in range(r.SHARDS):
        payload=torch.load(str(run/side/f"shard{i}.pt"),mmap=True,map_location='cpu',weights_only=True)
        assert payload['index']==i and payload["meta"]==r.metadata(side,"RWR0")
        _,_,_,base,_,_,_,original,shift,agree,info=payload['data']
        left,right,single=r.paired_indices(info)
        assert torch.equal(agree[left],agree[right])
        observed=torch.stack([t[:,:,0].long() for t in (base,original,shift,r.consensus(original,shift))],1)
        pieces.append((info[left],observed[left],observed[right]))
    meta,a,b=[torch.cat(e) for e in zip(*pieces,strict=True)]
    assert len(a)==21600 and meta[:,0].unique().numel()==1200
    for j,kind in enumerate(('natural','original','shifted','consensus')):
        for v,view in enumerate([*r.b.VIEWS[1:],'six']):
            mask=meta[:,3]==v if v<6 else torch.ones(len(meta),dtype=torch.bool)
            for name,sl in [('raw',slice(0,1)),('detail',slice(1,None)),('all',slice(None))]:
                x,y=a[mask,j,sl],b[mask,j,sl]
                fa,fb=x==1,y==1
                ha,hb=x==2,y==2
                left,right=fa.any(1),fb.any(1)
                def n(field):
                    return int(field.sum())
                shared=(fa&fb).any(1)
                danger=(fa&hb)|(ha&fb)
                out.append(dict(side=side,reference=kind,scene=view,actions=name,pairs=len(x),
                    eligible=n(left|right),one_noise_only=n(left^right),both=n(left&right),
                    common=n(shared),different_required=n(left&right&~shared),
                    fix_vs_harm=n(danger.any(1)),fix_actions=n(fa)+n(fb),harm_actions=n(ha)+n(hb),
                    repeat_fix_actions=2*n(fa&fb),reverse_actions=n(danger),
                    only_dangerous_fix=n((left&(~fa|hb).all(1))|(right&(~fb|ha).all(1)))))
print(json.dumps(out))
