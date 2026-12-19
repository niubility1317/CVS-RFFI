"""Source-only controlled branch substitutions, with one excluded receiver head per row."""
import torch
import sys,json
import dual_timescale_run as r
import dual_timescale as m
from fit import load,policy
b=r.b

@torch.no_grad()
def audit(side):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    (x,d,t,_,rx,_),groups,_=r.measured(side)
    inds=torch.cat(groups[:2]).cuda()
    ids=torch.cat([r.replay.source(side,j)[1] for j in range(8)])
    assert torch.equal(ids[:,1].cuda().repeat(2),rx[inds])
    q=r.teachers(side,ids).view(2,21600,6,4).mean(0)
    mu0=(q[:,:,0]-q[:,:,1]).repeat(2,1).cuda()
    real=t[inds,:,2]
    observed=r.stable.signed(t[inds,:,0].long())
    assert len(real)==43200
    results=[]
    for lead in m.ARMS[12::4]:
        path=b.RUNS/r.RUN/side/lead
        meta=b.read(path/"frozen.json")
        assert all(meta[k]==v for k,v in r.metadata(side,lead).items())
        state=torch.load(path/"final.pt",map_location="cpu",weights_only=True)
        net=m.Response()
        net.load_state_dict({k[5:]:v for k,v in state.items() if k.startswith('risk.')},strict=True)
        net.eval().requires_grad_(False).cuda()
        cfg=m.config(lead)
        batches=[]
        for part in inds.split(480):
            output=net(x[part],d[part])
            scores=m.prediction(output,cfg)
            loc=(rx[part],torch.arange(len(part),device=x.device))
            y,mu,offset,var,seq,w=m.components(output,cfg)
            batches.append(tuple(k[loc] for k in (scores,y,mu,offset,w)))
        scores,y,mu,offset,w=[torch.cat(v) for v in zip(*batches,strict=True)]
        assert torch.equal(scores[:,:,0],y)
        harm=scores[:,:,1]
        ok=scores[:,0,2]>scores[:,0,3]
        choices={'predicted_mean':mu,'predicted_full':y,'no_shrink':mu+offset,
                 'mean_from_30':mu0,'known_mean_add_prediction':mu0+offset*w,
                 'predicted_mean_known_offset':mu+(real-mu0),'known_current':real}
        for mode in ('positive','protected'):
            prev=None
            for name,value in choices.items():
                if name=='no_shrink' and not cfg['shrink']:
                    continue
                value=value.clamp(-1.,1.)
                z=value if mode=='positive' else value-.25*harm
                v,i=z.max(1)
                take=v>0
                if mode=='protected':
                    take=take&ok
                selected=torch.where(take,i+1,0)
                if name=='predicted_full' and mode=='protected':
                    assert torch.equal(selected,m.select(m.group(lead)[2],scores[None]))
                if prev is None:prev=selected
                result=observed.gather(1,i[:,None])[:,0]*take.long()
                fix=int((result==1).sum())
                cost=int((result==-1).sum())
                results.append(dict(side=side,group=lead,rule=mode,source=name,n=len(take),
                    active=int(take.sum()),different=int((selected!=prev).sum()),fix=fix,harm=cost,
                    net=fix-cost,mean_abs=float(value.abs().mean()),mean_weight=float(w.mean()),
                    mean_offset=float(offset.abs().mean()),mean_stable=float(mu.abs().mean())))
    print(json.dumps(results,allow_nan=False))

if __name__=='__main__':
    policy()
    audit(sys.argv[1])
