"""After-scoring source-only discrimination of corrections versus damage, fixed weights."""
import json,sys
import torch
import numpy as np
from fit import policy,load
import native_pair_run as r
import native_pair as m
from detail_residual import rms
from fingerprint_preserve import margin
b=r.b


def auc(x,y):
    # Tie-aware probability of one recovery scoring higher than one harmful change.
    pos=x[y==1].double()
    neg=x[y==-1].double()
    if len(pos)==0 or len(neg)==0:return None
    return float(((pos[:,None]>neg).double()+.5*(pos[:,None]==neg).double()).mean())


@torch.no_grad()
def probe(side,index):
    if side=='wisig':
        import rx_run
        rx_run.bind()
    key=m.ARMS[index*8]
    p=b.RUNS/r.RUN/side/key
    meta=b.read(p/'frozen.json')
    assert all(meta[k]==v for k,v in r.metadata(side,key).items())
    model=load(p/'final.pt',m.Recovery(key,b.N[side])).eval().requires_grad_(False).cuda()
    ids=b.held_ids(side)
    assert len(ids)==len(np.unique(ids))==300
    clean=b.tensor(b.roles(side,'U_s')[0][ids])
    clean=clean/rms(clean)
    ref,exact,_=b.get_reader(side)
    guard=r.FrozenStudy('FG04')
    guard.begin_reader(ref)
    def read(w):
        return torch.cat([b.forward(ref,exact(batch),side)[0] for batch in w.split(64)])
    def swap(t):
        return torch.cat(t.chunk(2)[::-1])
    records=[]
    for scene,view in enumerate(b.VIEWS[1:]):
        data=np.load(b.source_parent(side)/'R0'/(view+'.npy'),mmap_mode='r',allow_pickle=False)
        assert data.shape==(300,2 if side=='wisig' else 4,b.N[side])
        rng=torch.Generator(device='cuda').manual_seed(2026123690+scene)
        for j in range(0,300,16):
            sl=slice(j,j+16)
            y,s=b.tensor(data[sl,0]),b.tensor(data[sl,1])
            twin=s+rms(y-s)*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
            observed=torch.cat((y,twin))
            teacher=read(clean[sl]).repeat(2,1)
            label=teacher.argmax(1)
            a,waves,values=model.proposals(observed)
            logits=read(torch.cat((a[:,None],waves),1).flatten(0,1)).view(len(a),4,-1)
            pred=logits.argmax(2)
            hit=pred==label[:,None]
            def change(v):return v[:,1:]-v[:,:1]
            hard=change(hit.float())
            soft=change(r.support(logits,label[:,None]))
            realized=.5*(soft+hard)
            top=logits.topk(2,dim=2).values
            confidence=change(top[:,:,0]-top[:,:,1])
            posterior=swap(logits.softmax(2)).mean(1)
            other=change(posterior.gather(1,pred))
            scores=torch.cat((values,confidence[:,:,None],other[:,:,None],swap(realized)[:,:,None]),2)
            assert scores.isfinite().all()
            records.append(torch.cat((hard[:,:,None],scores),2).cpu())
    guard.end_reader(ref)
    result=torch.cat(records)
    assert result.shape==(3600,3,7)
    rows=[]
    for i,branch in enumerate(('literal','native','detail')):
        effect=result[:,i,0]
        for j,method in enumerate(('simple','local','hard','margin','posterior_twin','teacher_twin')):
            score=result[:,i,j+1]
            fix=effect>0
            harm=effect<0
            active=score>0
            rows.append(dict(side=side,lead=key,branch=branch,method=method,n=len(score),
                      fix=int(fix.sum()),harm=int(harm.sum()),active=int(active.sum()),
                      fix_kept=int((fix&active).sum()),harm_kept=int((harm&active).sum()),
                      auc=auc(score,effect),mean=float(score.mean()),sd=float(score.std()),
                      mean_fix=float(score[fix].mean()) if fix.any() else None,
                      mean_harm=float(score[harm].mean()) if harm.any() else None))
    print(json.dumps(rows,allow_nan=False))


if __name__=='__main__':
    policy()
    probe(sys.argv[1],int(sys.argv[2]))
