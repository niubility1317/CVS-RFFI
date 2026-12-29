"""Joint default head: source-only confidence diagnostics without enrollment examples."""
import numpy as np

from .metrics import ranking
from .prefix import ODDS, DRIFT
from .source import require


def score_fields(x):
    x=np.asarray(x,dtype=np.float64)
    require(x.shape[-1]==4 and np.isfinite(x).all(),'Expected four finite native logits')
    best=np.sort(x,axis=-1)
    largest=best[...,-1]
    return dict(logit=largest,margin=largest-best[...,-2],
                msp=1./np.exp(x-largest[...,None]).sum(-1))


def fit(x):
    require(x.shape==(12,4,70,4),'Only the strict L grid may set the head cutoffs')
    correct=x.argmax(-1)==np.arange(4)[None,:,None]
    n=int(correct.sum())
    require(n>0,'No correct native predictions on L')
    return dict(correct=n,cutoffs={k:float(np.sort(s[correct])[n//20])
                                  for k,s in score_fields(x).items()})


def reject_at_95(known,unknown,hit):
    # A diagnostic ROC ordinate, never exported as a calibration threshold.
    correct=np.sort(known[hit])
    if not len(correct):
        return None
    return float((unknown<correct[len(correct)//20]).mean())


def evaluate(x,trained,held,state):
    require(x.shape[:2]==(15,6) and x.shape[2] in (20,300)
            and sorted(trained+held)==list(range(6)) and len(held)==2,'Wrong source head evaluation')
    fields=score_fields(x)
    correct=x[:,trained].argmax(-1)==np.arange(4)[None,:,None]
    output={}
    for group,sel in [('rx8',slice(12,15)),('seen',slice(0,12))]:
        ok=correct[sel]
        part={}
        for key,field in fields.items():
            known=field[sel][:,trained]
            unseen=field[sel][:,held]
            tau=state['cutoffs'][key]
            auc,oscr,ccr=np.mean([ranking(a,b,c) for a,b,c in zip(known,unseen,ok)],axis=0)
            rates=[reject_at_95(a,b,c) for a,b,c in zip(known,unseen,ok)]
            r95=None if None in rates else float(np.mean(rates))
            part[key]=dict(reject95=r95,auc=float(auc),oscr=float(oscr),ccr10=float(ccr),tau=tau,
                           C=float((known>=tau).mean()),R=float((unseen<tau).mean()),
                           A=float(((known>=tau)&ok).mean()),loss=float(((known<tau)&ok).mean()),
                           known_mean=float(known.mean()),unknown_mean=float(unseen.mean()))
        msp=fields['msp'][sel]
        output[group]=dict(closed=float(ok.mean()),n_known=int(ok.size),
            n_unseen=int(msp[:,held].size),unknown_p95=float((msp[:,held]>=.95).mean()),
            known_correct_p95=float(((msp[:,trained]>=.95)&ok).mean()),
            unknown_p95_by_tx={str(t):float((msp[:,t]>=.95).mean()) for t in held},scores=part)
    return output


def log_odds(x,labels):
    import torch
    own=x.gather(1,labels[:,None]).squeeze(1)
    mask=labels[:,None]==torch.arange(4,device=x.device)
    return own-x.masked_fill(mask,-torch.inf).logsumexp(1)


def moved(features,shared):
    """Both sides use intact training records; only the direction estimate is detached."""
    from torch.nn import functional as F
    require(features.shape in ((88,160),(96,160)),'Unexpected training domain layout')
    x=F.normalize(features,dim=-1).reshape(2,4,-1,160)
    centers=x.detach().mean(2,keepdim=True)
    step=centers-centers.flip(0)
    if shared:
        step=step.mean(1,keepdim=True)
    return F.normalize(x+step,dim=-1).reshape_as(features)


def shifted_penalty(classify,x,y,mode):
    import torch
    from torch.nn import functional as F
    require(mode in DRIFT and x.shape==(len(y)+24,160),'Wrong extrapolation task')
    real=x[:len(y)]
    original=classify(x)
    virtual=original[len(y):]
    shift=moved(real,mode in ('driftmean','driftmeanflat'))
    if mode in ('driftbase','driftflat'):
        shift=F.normalize(real,dim=-1)
    changed=classify(shift)
    keep=F.softplus(np.log(19.)-log_odds(changed,y)).mean()
    uniform=-F.log_softmax(virtual,dim=-1).mean()-np.log(4.)
    raw=None if mode=='driftbase' else uniform if mode=='driftflat' else keep
    if mode in ('driftmeanflat','drifttxflat'):
        raw=raw+uniform
    def hit(s):
        return (s.softmax(-1).gather(1,y[:,None])>=.95).float().mean()
    logs=torch.stack((keep,uniform,hit(original[:len(y)]),hit(changed),
                      (changed.argmax(-1)==y).float().mean(),1.-F.cosine_similarity(shift,real).mean()))
    return raw,logs.detach()


def penalty(logits,y,mode):
    import torch
    from torch.nn import functional as F
    require(logits.shape==(len(y)+24,4) and len(y) in (88,96),'Wrong paired batch')
    virtual=logits[len(y):]
    truth=logits[:len(y)].gather(1,y[:,None])
    uniform=-F.log_softmax(virtual,dim=-1).mean()-np.log(4.)
    rank=F.softplus(1.+virtual.amax(-1)[None,:]-truth).mean()
    if mode in ODDS:
        edge=np.log(19.)
        keep=F.softplus(edge-log_odds(logits[:len(y)],y)).mean()
        cap=F.softplus(log_odds(virtual,virtual.argmax(1))-edge).mean()
        raw={'oddsbase':None,'oddsreal':keep,'oddsflat':uniform,
             'oddspair':keep+uniform,'oddscap':cap,'oddsboth':keep+cap}[mode]
        return raw,torch.stack((keep,cap,(virtual.softmax(-1).amax(-1)>=.95).float().mean(),
                                (logits[:len(y)].softmax(-1).gather(1,y[:,None])>=.95).float().mean())).detach()
    raw={'flathead':uniform,'flatjoint':uniform,'peakhead':rank,'peakjoint':rank,
         'headbase':None,'headneg':None}[mode]
    return raw,torch.stack((uniform,rank,virtual.softmax(-1).amax(-1).mean(),truth.mean())).detach()
