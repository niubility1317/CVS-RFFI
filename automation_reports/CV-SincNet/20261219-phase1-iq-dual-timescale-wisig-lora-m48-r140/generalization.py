"""Compare trained and excluded heads on identical pairs, using source measurements only."""
import torch
import json,sys
import dual_timescale_run as r
from dual_timescale import ARMS,config
from dual_timescale import Response,prediction
from fit import policy
b=r.b


@torch.no_grad()
def analyze(side):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    (x,change,t,level,rx,_),blocks,_=r.measured(side)
    ix=torch.cat(blocks[:2]).cuda()
    actual=t[ix,:,0].long()
    fix=actual==1
    harm=actual==2
    assert not (fix.any(1)&harm.any(1)).any()
    base=fix.long()-harm.long()
    result=[]
    for lead in ARMS[::4]:
        path=b.RUNS/r.RUN/side/lead
        meta=b.read(path/"frozen.json")
        assert all(meta[k]==v for k,v in r.metadata(side,lead).items())
        state=torch.load(path/"final.pt",map_location="cpu",weights_only=True)
        net=Response()
        net.load_state_dict({n[5:]:v for n,v in state.items() if n.startswith("risk.")},strict=True)
        net.eval().requires_grad_(False).cuda()
        evidence=[]
        noise=[]
        for sl in ix.split(640):
            output=net(x[sl],change[sl])
            evidence.append(prediction(output,config(lead))[...,0])
            noise.append(output[-2])
        p=torch.cat(evidence,1)
        q=torch.cat(noise,1)
        i,j=torch.triu_indices(7,7,offset=1,device=x.device)
        v=torch.cat((base.new_zeros(len(base),1),base),1)
        order=(v[:,i]-v[:,j])[None]
        clear=order!=0
        advantage=torch.cat((torch.zeros_like(p[:,:,:1]),p),2)
        positive=(advantage[:,:,i]-advantage[:,:,j])*order>0
        left,right=p.chunk(2,1)
        a,b0=base.chunk(2)
        flips=(a*b0<0)[None]
        diff=(left-right)*a[None]
        truth=level[ix]
        dn=truth[:21600]-truth[21600:]
        pred=q[:,:21600]-q[:,21600:]
        held=torch.arange(5,device=x.device)[:,None]==rx[ix][None]
        assert torch.equal(held[:,:21600],held[:,21600:])
        assert flips.sum()==[280,1620][int(side=='lora')]
        for name,which in [('excluded',held),('in_training',~held)]:
            valid=which[:,:21600]
            mask=valid[...,None]&flips
            sample=which[:,:,None]&clear
            observed=sample&(i>0)
            anchor=sample&(i==0)
            def n(t):
                return int(t.sum())
            def corr(a,b):
                a=a.flatten().double()
                b=b.flatten().double()
                x=a-a.mean()
                y=b-b.mean()
                return float((x*y).sum()/((x*x).sum()*(y*y).sum()).sqrt())
            real=dn[None].expand(5,-1,-1)[valid]
            est=pred[valid]
            result.append(dict(side=side,group=lead,heads=name,rows=n(which),flips=n(mask),
                  correct=n(mask&(diff>0)),reversal_acc=float((diff[mask]>0).double().mean()),
                  median_difference=float(diff[mask].median()),large_margin=n(mask&(diff>1)),
                  comparisons=n(observed),win=n(positive&observed),rank_acc=n(positive&observed)/n(observed),
                  keep_comparisons=n(anchor),keep_win=n(positive&anchor),
                  noise_corr=corr(q[which],truth[None].expand(5,-1,-1)[which]),
                  noise_mae=float((q-truth[None])[which].abs().mean()),
                  delta_corr=corr(est,real),delta_mae=float((est-real).abs().mean()),
                  zero_delta_mae=float(real.abs().mean()),delta_sign=float((est*real>0).double().mean())))
    print(json.dumps(result,allow_nan=False))


if __name__=="__main__":
    policy()
    analyze(sys.argv[1])
