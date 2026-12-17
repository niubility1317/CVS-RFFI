"""Average seeds within the same physical receiver before cluster resampling."""
import csv
import numpy as np
from panel import IMPACT_ARMS,SAMPLE_FIELD_ARMS


def contrasts(sample=False):
    if sample:
        for i,a in enumerate(SAMPLE_FIELD_ARMS):
            for ref in ("TC1","CFX5","BIP0","BIP2","BIP9","BIP11","BIP12",*SAMPLE_FIELD_ARMS[:i]):
                yield a,ref
        return
    for a in IMPACT_ARMS:
        for b in ("TC1","CFX5","BIP12",*IMPACT_ARMS[:3]):
            if a!=b:
                yield a,b


def resample(hits,rx,side,*,sample=False,view=None):
    receivers,index=np.unique(rx,return_inverse=True)
    sizes=np.bincount(index)*(6 if view is None else 1)
    rng=np.random.default_rng(2026122710+int(side=="lora"))
    draws=rng.integers(len(receivers),size=(20000,len(receivers)))
    denom=sizes[draws].sum(1)
    def candidates(k):
        if k=="TC1":
            return np.broadcast_to(hits[k],(3,*hits[k].shape))
        return np.stack([hits[k+s] for s in ("","B","C")])
    counts={}
    for k in sorted({v for pair in contrasts(sample) for v in pair}):
        q=candidates(k)
        selected=q[:,1:] if view is None else q[:,view:view+1]
        counts[k]=np.stack([np.bincount(index,weights=m.sum(0)) for m in selected])
    result={}
    for a,b in contrasts(sample):
        delta=counts[a]-counts[b]
        mean=delta.mean(0)
        boot=100*mean[draws].sum(1)/denom
        point=delta.sum(1)*100/sizes.sum()
        result[a,b]=(point,boot)
    return result


def save_intervals(path,summaries,*,sample=False):
    with path.open("x",encoding="utf8",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["a","b","side","A_pp","B_pp","C_pp","mean_pp","sd_pp","lower","upper"])
        for a,b in contrasts(sample):
            w=summaries["wisig"][a,b]
            l=summaries["lora"][a,b]
            joint=tuple((x+y)*.5 for x,y in zip(w,l,strict=True))
            for side,(points,boot) in zip(("wisig","lora","equal"),(w,l,joint),strict=True):
                writer.writerow([a,b,side,*points,points.mean(),points.std(ddof=1),*np.quantile(boot,[.025,.975])])
