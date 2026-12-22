"""Frozen FRQ9 diagnostics on source U training observations only."""
import json

import torch

import twc_frequency_run as run
from sfx5_mobile import phase_fit,rms
from iq_inverse import delay,gradient


def projected(target,x,signal,width,complex_scale):
    x = x.reshape(-1,width)
    y = target.reshape(-1,width)
    c = signal.reshape(-1,width)
    coeff = (c.conj()*(y-x)).sum(1,True)/(c.abs().square().sum(1,True)+width*1.e-5)
    if not complex_scale:
        coeff = coeff.real
    return (x+coeff*c).reshape_as(target),coeff.reshape(len(target),-1)


@torch.no_grad()
def run_side(side):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    ids = run.prev.bank.r.bank.ids_for(side)
    net = run.restore(side,"FRQ9")
    gen = torch.Generator().manual_seed(run.SEED)
    values = []
    for j in (0,3,8,11):
        obj = run.prev.source(side,j,ids)
        ix,_ = next(run.prev.bank.batches(gen))
        q = {k:v[ix] for k,v in obj["data"].items()}
        out,obs,z,edits,h = net.details(q["y"],q["initial"],q["logit"])
        scale = rms(q["final"])
        t = phase_fit(q["final"],out)/scale
        out = out/scale
        obs = obs/scale
        z = z/scale
        total = out-obs
        initial = q["initial"]/scale
        raw = q["y"]/rms(q["y"])
        shift = q["logit"].softmax(1)[:,1:]
        received = raw+shift*(delay(raw,-24)-raw)
        summary = {"unaltered":(t-out).abs().square().mean(1),
                   "pre_edit":(t-obs).abs().square().mean(1)}
        for width,kind in [(t.size(1),"packet"),(128,"128"),(32,"32")]:
            for cm,label in ((False,"real"),(True,"complex")):
                estimator,factor = projected(t,obs,total,width,cm)
                summary[kind+"_"+label] = (estimator-t).abs().square().mean(1)
                if kind=="packet" and not cm:
                    summary["small"] = (factor[:,0]<.75).float()
                    summary["large"] = (factor[:,0]>1.25).float()
            dirs = torch.stack((z-obs,edits[:,0]/scale,edits[:,1]/scale,
                               obs-initial,received-out,gradient(out),out),-1)
            for dim in (3,7):
                D = dirs[:,:,:dim].reshape(-1,width,dim)
                y = (t-out).reshape(-1,width,1)
                gram = D.mH@D
                diag = .01*gram.diagonal(dim1=1,dim2=2).real+width*1.e-5
                delta = D@torch.linalg.solve(gram+torch.diag_embed(diag),D.mH@y)
                summary[kind+"_basis"+str(dim)] = ((y-delta).abs().square()
                                                .reshape(len(t),-1).mean(1))
        for i,ix0 in enumerate(ix):
            values.append(dict(side=side,shard=j,scene=int(ix0%6) if i<48 else -1,
                               **{k:float(v[i]) for k,v in summary.items()}))
    out = []
    for scene in (-2,-1,0,1,2,3,4,5):
        group = [o for o in values if o['scene']==scene or (scene==-2 and o['scene']>=0)]
        out.append(dict(side=side,scene=scene,n=len(group),
                        **{k:sum(o[k] for o in group)/len(group) for k in summary}))
    return out


if __name__=="__main__":
    torch.set_num_threads(2)
    print(json.dumps(run_side("lora")+run_side("wisig")))
