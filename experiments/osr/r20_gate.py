"""An absolute support-distance gate for the released SCALR R20 local_full reader."""
from pathlib import Path
import numpy as np

from experiments.pamf_phase2_practical.milkr import scalr_local as r20
from experiments.pamf_phase2_practical.milkr.scalr_transfer import physical_folds

ARMS = ('same_r06','local_distance','local_peak','relative','absolute','local_agree','rescue','veto')
PRIMARY = 'rescue'
VERSION = 'osr-r20-1'


def measurements(local,dist,y):
    """Use pre-group logits, and absolute distances that survive additive logit shifts."""
    n,c = local.shape
    idx = np.arange(n),local.argmax(1)
    distances = np.stack([np.sort(dist[:,y==i],axis=1)[:,:3].mean(1) for i in range(c)],1)
    gap = np.sort(local,axis=1)[:,-1]-np.sort(local,axis=1)[:,-2]
    best = distances.min(1)
    relative = np.log((np.median(distances,axis=1)+1e-8)/(best+1e-8))
    return np.column_stack((-best,local[idx],relative,-distances[idx],gap))


def calibrate(f,y,ids):
    x = r20.blocks(f)
    scores = np.empty((len(x),5))
    for train,test in physical_folds(y,ids):
        local = r20.Local.fit(x[train],y[train],'joint')
        z,dist = local.predict(x[test])
        # Equal weights: a held row cannot affect the local head that scores it.
        scores[test] = measurements(z.mean(2),dist,y[train])
    mid = np.median(scores,0)
    scale = np.maximum(np.quantile(scores,.75,axis=0)-np.quantile(scores,.25,axis=0),1e-6)
    z = (scores-mid)/scale
    absolute = (z[:,0]+z[:,2]+z[:,3])/3
    return np.r_[mid,scale,np.quantile(z,.05,axis=0),np.quantile(absolute,.05),
                 np.quantile(absolute,.5),np.quantile(absolute,.01)]


def decide(cal,m,base,agrees):
    z = (m-cal[:5])/cal[5:10]
    absolute = (z[:,0]+z[:,2]+z[:,3])/3
    confident = np.minimum(absolute-cal[16],z[:,4])
    confident = np.where(agrees,confident,np.minimum(confident,-1e-9))
    local = absolute-cal[15]
    return np.column_stack([base,z[:,:3]-cal[10:13],local,
                            np.minimum(local,z[:,4]-cal[14]),np.maximum(base,confident),
                            np.minimum(base,absolute-cal[17])])


class Gate:
    def __init__(self,cal,y,version):
        self.cal,self.y,self.version = cal,y,version

    @classmethod
    def register(cls,step):
        return cls(calibrate(step.features,step.y,step.ids),step.y,step.version)

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez(f,cal=self.cal,y=self.y,version=self.version,schema=VERSION)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['schema'])!=VERSION or f['cal'].shape!=(18,):
                raise ValueError('Wrong R20 verification schema')
            return cls(f['cal'],f['y'],str(f['version']))

    def evaluate(self,chain,mapped,base):
        step = chain[-1]
        if self.version!=step.version or not np.array_equal(self.y,step.y):
            raise ValueError('Wrong registration coordinates')
        full,dist,raw = r20.infer(chain,mapped)
        scores = full['local_full']
        # Apply the same uniform channel weights as physical leave-out calibration.
        z,_ = step.banks['joint'].predict(r20.blocks(mapped))
        m = measurements(z.mean(2),dist,self.y)
        accepts = decide(self.cal,m,np.asarray(base),scores.argmax(1)==raw.argmax(1))
        return scores,accepts,raw,dist.min(1),m

    def verify_one(self,chain,mapped,r06_margin,arm=PRIMARY):
        if len(mapped['teacher_probs'])!=1:
            raise ValueError('One packet required')
        scores,g,raw,_,m = self.evaluate(chain,mapped,[r06_margin])
        candidate = min(range(scores.shape[1]),key=lambda j:(-scores[0,j],chain[-1].names[j]))
        return dict(candidate=candidate,margin=float(g[0,ARMS.index(arm)]),
                    accepted=bool(g[0,ARMS.index(arm)]>=0),evidence=m[0].tolist(),
                    raw_scores=raw[0].tolist(),version=self.version)
