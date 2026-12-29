"""Score-only geometry check on the saved WiSig source validation embeddings.
No test or Phase2 observations. No model or threshold update.
"""
from pathlib import Path
import argparse,json
import numpy as np


def unit(z):
    return z/np.linalg.norm(z,axis=-1,keepdims=True).clip(1.e-12)


def inspect(p):
    with np.load(p/'V_clean.npz',allow_pickle=False) as f:
        z=f['z'].reshape(15,6,300,-1).astype(float)
        pred=f['pred']
        ids=f['ids']
    assert len(set(ids))==27000
    assert np.max(abs(np.linalg.norm(z,axis=-1)-1))<1.e-5
    z=unit(z)
    y=np.tile(np.arange(6).repeat(300),15)
    support=z[:,:,:5]
    centers=unit(support.mean(2))
    scales=(1-(support*centers[:,:,None]).sum(-1)).mean(2)
    avg=scales.mean(1,keepdims=True)
    scales=scales.clip(avg/2,2*avg).clip(1.e-6)
    totals=[]
    g=np.arange(6)
    for a in range(15):
        for b in range(15):
            if a//3==b//3 or a%3==b%3:
                continue
            score=z[b,:,5:]@centers[a].T
            same=score[g,:,g]
            other=np.where(np.eye(6,dtype=bool)[:,None,:],-np.inf,score).max(2)
            p0=score.argmax(2)
            p1=((1-score)/scales[a]).argmin(2)
            top=np.exp((score-score.max(2,keepdims=True))/.1).sum(-1)**-1
            totals.append([float((p0==g[:,None]).mean()),float((p1==g[:,None]).mean()),
                           float((p0!=p1).mean()),float(same.mean()),float(other.mean()),
                           float(top.mean()),float(top.max()),float(scales[a].max()/scales[a].min())])
    t=np.asarray(totals)
    assert len(t)==120
    return dict(ground_accuracy=float((y==pred).mean()),emitted=np.bincount(pred,minlength=6).tolist(),
            variance=float(z.reshape(-1,z.shape[-1]).var(0).sum()),max_norm_error=float(abs(np.linalg.norm(z,axis=-1)-1).max()),
            paired_directions=len(t),cosine_top1=float(t[:,0].mean()),scaled_top1=float(t[:,1].mean()),
            changed=float(t[:,2].mean()),genuine=float(t[:,3].mean()),rival=float(t[:,4].mean()),
            mean_probe_confidence=float(t[:,5].mean()),max_probe_confidence=float(t[:,6].max()),
            mean_scale_ratio=float(t[:,7].mean())),ids


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('main','fixed','out'):
        parser.add_argument(k,type=Path)
    a=parser.parse_args()
    primary,keys=inspect(a.main)
    control,ids=inspect(a.fixed)
    assert np.array_equal(keys,ids)
    data=json.dumps(dict(main=primary,fixed=control),ensure_ascii=False,indent=2,allow_nan=False)
    a.out.write_text(data+'\n',encoding='utf-8')
    print(data)
