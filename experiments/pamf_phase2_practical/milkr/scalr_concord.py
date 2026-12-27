"""R74. Complementary observations for cohort comparisons with R70 initial ranks."""
import numpy as np

from . import scalr_exchange as ex

core,band,loc=ex.core,ex.band,ex.loc
NAMES=('concord_rank','concord_off','concord_anchor','concord_direct','concord_pool','concord')


def context_kernel(left,right,x,y,subbands):
    """Three unit-diagonal kernels complementary to the aligned phase kernel."""
    latent=loc.affinity(loc.blocks(left),loc.blocks(right)).mean(0)
    wave=core.wave.kernels(x,y).mean(0)
    return latent+wave+subbands.mean(0)


class Bank(ex.Bank):
    @classmethod
    def fit(cls,h,bank):
        base=ex.parent.Bank.fit(h,bank)
        x,y=bank.support,h.y
        sub=band.gram(x,x)
        old=y<h.features['teacher_probs'].shape[1]
        ops=tuple(core.Adaptation.fit(x,y,sub[0],mask,mode) for mask,mode in
                  ((np.ones(len(y),bool),'joint'),(old,'old')))
        a,b=[ex.auxiliary(op,x,sub[0],training=True) for op in ops]
        z=context_kernel(h.features,h.features,x,x,sub)
        spaces=tuple(ex.Geometry.fit(.25*(z+g),y,embedding_weight=2.) for g in (.5*(a+b),b))
        return cls(**vars(base),changes=ops,spaces=spaces)


def advance(previous,base,prior,updated,local,phase,joint,teacher,pooled,anchor,dist,name):
    if name not in NAMES:
        raise ValueError('Unknown multiview competition rule')
    if name=='concord_anchor':
        pooled=anchor
    mixed=.5*(pooled+anchor)
    out=core.advance(previous,base,prior,updated,local,phase,joint,teacher,mixed,
                     correct_old=name!='concord_off')
    if name not in ('concord_off','concord_pool'):
        # Rebuild initial ranks directly from B with R70 evidence, preserving their group peak.
        old=out[:,:base.shape[1]]
        old[:]=loc.center(base+pooled[:,:base.shape[1]])+old.max(1,keepdims=True)
    if name=='concord_rank':
        return out
    k=previous.shape[1]
    i=np.arange(len(out))
    p=out[:,:k].argmax(1)
    q=k+out[:,k:].argmax(1)
    metric=band.normalize(-dist[-1]**2)
    win=metric.argmax(1)
    eligible=(win==dist[1].argmin(1)) & (win!=mixed.argmax(1))
    vote=np.tanh(metric[i,p]-metric[i,q])
    if name!='concord_direct':
        vote*=eligible
    out[:,:k]+=vote[:,None]
    return out


def infer(chain,states,f,*,controls=False,only=None,diagnostics=None):
    if controls:
        raise ValueError('Use matched reference predictions')
    x=core.wave.project(f['observed_iq'])
    keys=NAMES if only is None else (only,)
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
        common=context_kernel(f,chain[j].features,x,banks[0].support,cross)
        dist=op.spaces[0].distances(.25*(common+.5*(a+b)))
        if j:
            for key in keys:
                use=op.spaces[1].distances(.25*(common+b)) if key=='concord_anchor' else dist
                result[key]=advance(result[key],base,prior,updated,local,ph,joint,f['teacher_probs'],
                                    pooled,anchor,use,key)
    if only is None:
        result['concord_start']=result['concord'] if j else base+pooled
    h=chain[-1]
    nearest=np.stack([distance[:,h.y==i].min(1) for i in range(len(h.names))],1)
    if diagnostics is not None:
        diagnostics.append(np.concatenate([nearest[None],dist]).astype(np.float32))
    return result,nearest,current,z,dist


def predict_one(chain,states,mapped,*,correct_old=True):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('Only a single observation is allowed')
    key='concord' if correct_old else 'concord_off'
    result,near,raw,z,dist=infer(chain,states,mapped,only=key)
    return ex.single_result(chain,states,result[key],near,raw,z,dist,correct_old,
                            'four_view_whitened_ridge_v1')
