"""R78. Renew old and novel rankings, using separate native PAMF and phase evidence."""
from dataclasses import dataclass,fields
import numpy as np

from . import scalr_concord as cc, scalr_prism as prism

ex,core,band,loc=cc.ex,cc.core,cc.band,cc.loc
NAMES=('renew_old','renew_rank','renew_gate','renew_off','renew_anchor','renew')
DISTANCES=(*ex.DISTANCES,'native')


def center_off(K):
    """U-center with zero diagonal so self-pairs do not dominate K=4 training."""
    n=K.shape[-1]
    z=K.copy()
    i=np.arange(n)
    z[...,i,i]=0.
    sums=z.sum(-1,keepdims=True)
    z-=(sums+sums.swapaxes(-2,-1))/(n-2)-sums.sum(-2,keepdims=True)/((n-1)*(n-2))
    z[...,i,i]=0.
    return z.reshape(-1,n*n)

def reliability(G,y):
    """Redundancy-penalized alignment, clipped and shrunk halfway to uniform."""
    v=center_off(G)
    v/=np.linalg.norm(v,axis=1,keepdims=True).clip(min=1e-12)
    t=center_off((y[:,None]==y[None]).astype(float))
    alpha=(v@t.T).ravel()/np.linalg.norm(t)
    w=np.linalg.solve(v@v.T+np.eye(len(v)),alpha).clip(min=0)
    total=w.sum()
    w=w/total if total>0 else np.full(len(w),1/len(w))
    return alpha,.5*w+.5/len(w)


@dataclass
class Bank(cc.Bank):
    native_weights: np.ndarray

    @classmethod
    def fit(cls,h,bank):
        base=cc.Bank.fit(h,bank)
        blocks=prism.pamf(h.features)
        g=loc.affinity(blocks,blocks)
        _,w=reliability(g,h.y)
        native=ex.Geometry.fit(np.tensordot(w,g,axes=1),h.y,embedding_weight=2.)
        return cls(**{**vars(base),'spaces':(*base.spaces,native)},native_weights=w)

    def payload(self):
        return dict(super().payload(),native_weights=self.native_weights)

    @classmethod
    def load(cls,file,h):
        base=cc.Bank.load(file,h)
        with np.load(file,allow_pickle=False) as data:
            native=ex.Geometry(**{f.name:data['spaces_2_'+f.name] for f in fields(ex.Geometry)})
            return cls(**{**vars(base),'spaces':(*base.spaces,native)},native_weights=data['native_weights'])


def advance(previous,base,prior,updated,local,phase,joint,teacher,pooled,anchor,dist,native,name):
    if name not in NAMES:
        raise ValueError('Unknown cohort renewal rule')
    if name=='renew_anchor':
        pooled=anchor
    args=(previous,base,prior,updated,local,phase,joint,teacher)
    mixed=.5*(pooled+anchor)
    if name=='renew_off':
        out=core.advance(*args,mixed,correct_old=False)
    else:
        out=cc.advance(*args,pooled,anchor,dist,'concord_rank')
    k,initial=previous.shape[1],base.shape[1]
    if name not in ('renew_off','renew_gate'):
        old=out[:,:initial]
        old[:]=loc.center(base+pooled[:,:initial]+anchor[:,:initial])+old.max(1,keepdims=True)
    if name not in ('renew_old','renew_gate'):
        # Only refresh ranks within each new cohort, preserving both group peaks.
        for lo,hi in ((initial,k),(k,out.shape[1])):
            if lo==hi:
                continue
            group=out[:,lo:hi]
            vote=band.normalize(-native[:,lo:hi]**2)
            agree=vote.argmax(1)==mixed[:,lo:hi].argmax(1)
            group[:]=loc.center(group+vote*agree[:,None])+group.max(1,keepdims=True)
    metric=band.normalize(-dist[-1]**2)
    winner=metric.argmax(1)
    aux=mixed.argmax(1)
    p=out[:,:k].argmax(1)
    q=k+out[:,k:].argmax(1)
    i=np.arange(len(out))
    ready=(winner==dist[1].argmin(1)) & (winner!=aux)
    bias=ready*np.tanh(metric[i,p]-metric[i,q])
    if name not in ('renew_old','renew_rank'):
        current=updated+phase.mean(0)+joint
        # On agreement use the confidence of the corresponding unmodified decision.
        bias+=np.tanh(loc._margin(previous))*((winner==p)&(aux==p))
        bias-=np.tanh(loc._margin(current[:,k:]))*((winner==q)&(aux==q))
    out[:,:k]+=bias[:,None]
    return out


def infer(chain,states,f,*,controls=False,only=None,diagnostics=None):
    if controls:
        raise ValueError('Use matched reference predictions')
    x=core.wave.project(f['observed_iq'])
    keys=NAMES if only is None else (only,)
    features=prism.pamf(f)
    for j,(updated,_,local,distance,z,_,cross) in enumerate(band.stages(chain,states,f)):
        banks,op=states[j]
        ph,joint=op.mappings[0].scores(x,cross[0])
        current=updated+ph.mean(0)+joint
        if not j:
            base,prior=current,updated.argmax(1)
            result={key:base for key in keys}
            if len(chain)>1:
                continue
        a,_,pooled=ex.auxiliary(op.changes[0],x,cross[0])
        b,_,anchor=ex.auxiliary(op.changes[1],x,cross[0])
        common=cc.context_kernel(f,chain[j].features,x,banks[0].support,cross)
        dist=op.spaces[0].distances(.25*(common+.5*(a+b)))
        latent=loc.affinity(features,prism.pamf(chain[j].features))
        native=op.spaces[2].distances(np.tensordot(op.native_weights,latent,axes=1))[-1]
        if j:
            for key in keys:
                use=op.spaces[1].distances(.25*(common+b)) if key=='renew_anchor' else dist
                result[key]=advance(result[key],base,prior,updated,local,ph,joint,f['teacher_probs'],
                                    pooled,anchor,use,native,key)
    if only is None:
        result['renew_start']=result['renew'] if j else base+pooled
    h=chain[-1]
    nearest=np.stack([distance[:,h.y==i].min(1) for i in range(len(h.names))],1)
    if diagnostics is not None:
        diagnostics.append(np.concatenate([nearest[None],dist,native[None]]).astype(np.float32))
    return result,nearest,current,z,dist,native


def predict_one(chain,states,mapped,*,correct_old=True):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('Only a single observation is allowed')
    key='renew' if correct_old else 'renew_off'
    result,near,raw,z,dist,native=infer(chain,states,mapped,only=key)
    data=ex.single_result(chain,states,result[key],near,raw,z,dist,correct_old,
                          'four_view_whitened_ridge_v1')
    data.update(native_distances=native[0],native_weights=states[-1][1].native_weights.copy())
    return data
