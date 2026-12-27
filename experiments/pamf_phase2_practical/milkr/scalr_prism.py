"""R76. Decompose frozen PAMF, retain the R74 competition test and require signed agreement."""
import numpy as np

from . import scalr_concord as cc

ex,core,band,loc=cc.ex,cc.core,cc.band,cc.loc
NAMES=('prism_native','prism_raw','prism_union','prism_off','prism_anchor','prism')
DISTANCES=(*ex.DISTANCES,'without_pamf')


def pamf(f):
    """C4/C8 of three SIG-TIME views, fused identity, time, frequency and PA."""
    v=loc.coordinates(f)
    paired=np.concatenate([v[:,:4],v[:,4:]],axis=2)/np.sqrt(2)
    branches=loc.blocks(f)[:,[2,3,5],:128]
    return np.concatenate([paired,branches],axis=1)


def contexts(left,right,x,y,sub):
    common=core.wave.kernels(x,y).mean(0)+sub.mean(0)
    native=loc.affinity(pamf(left),pamf(right)).mean(0)
    legacy=loc.affinity(loc.blocks(left),loc.blocks(right)).mean(0)
    return common+native,common+legacy,common


class Bank(ex.Bank):
    space_count=5

    @classmethod
    def fit(cls,h,bank):
        base=ex.parent.Bank.fit(h,bank)
        x,y=bank.support,h.y
        sub=band.gram(x,x)
        old=y<h.features['teacher_probs'].shape[1]
        ops=tuple(core.Adaptation.fit(x,y,sub[0],mask,mode) for mask,mode in
                  ((np.ones(len(y),bool),'joint'),(old,'old')))
        a,b=[ex.auxiliary(op,x,sub[0],training=True) for op in ops]
        new,legacy,raw=contexts(h.features,h.features,x,x,sub)
        mix=.5*(a+b)
        kernels=((new+mix)/4,(legacy+mix)/4,(new+b)/4,(legacy+b)/4,(raw+mix)/3)
        spaces=tuple(ex.Geometry.fit(g,y,embedding_weight=2.) for g in kernels)
        return cls(**vars(base),changes=ops,spaces=spaces)


def advance(previous,base,prior,updated,local,phase,joint,teacher,pooled,anchor,dist,guard,name):
    if name not in NAMES:
        raise ValueError('Unknown branch rule')
    if name=='prism_anchor':
        pooled=anchor
    args=(previous,base,prior,updated,local,phase,joint,teacher)
    if name in ('prism_native','prism_raw'):
        return cc.advance(*args,pooled,anchor,dist,'concord')
    mix=(pooled+anchor)/2
    if name=='prism_off':
        out=core.advance(*args,mix,correct_old=False)
    else:
        out=cc.advance(*args,pooled,anchor,guard,'concord_rank')
    k=previous.shape[1]
    p=out[:,:k].argmax(1)
    q=k+out[:,k:].argmax(1)
    i=np.arange(len(p))

    def compare(d):
        metric=band.normalize(-d[-1]**2)
        win=metric.argmax(1)
        ready=(win==d[1].argmin(1)) & (win!=mix.argmax(1))
        return ready,np.tanh(metric[i,p]-metric[i,q])

    ready,a=compare(guard)
    alt,b=compare(dist)
    if name=='prism_union':
        ready |= alt
    # Zero change for opposite signs or a tie. Preserve all within-cohort ranks.
    out[:,:k]+=np.where(ready & (a*b>0),.5*(a+b),0.)[:,None]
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
        new,legacy,raw=contexts(f,chain[j].features,x,banks[0].support,cross)
        mix=.5*(a+b)
        dist=op.spaces[0].distances((new+mix)/4)
        guard=op.spaces[1].distances((legacy+mix)/4)
        if 'prism_raw' in keys or diagnostics is not None:
            signal=op.spaces[4].distances((raw+mix)/3)
        if j:
            for key in keys:
                use,check=dist,guard
                if key=='prism_anchor':
                    use=op.spaces[2].distances((new+b)/4)
                    check=op.spaces[3].distances((legacy+b)/4)
                elif key=='prism_raw':
                    use=signal
                result[key]=advance(result[key],base,prior,updated,local,ph,joint,f['teacher_probs'],
                                    pooled,anchor,use,check,key)
    if only is None:
        result['prism_start']=result['prism'] if j else base+pooled
    h=chain[-1]
    nearest=np.stack([distance[:,h.y==i].min(1) for i in range(len(h.names))],1)
    if diagnostics is not None:
        diagnostics.append(np.concatenate([nearest[None],dist,signal[-1:]]).astype(np.float32))
    return result,nearest,current,z,dist


def predict_one(chain,states,mapped,*,correct_old=True):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('Only a single observation is allowed')
    key='prism' if correct_old else 'prism_off'
    result,near,raw,z,dist=infer(chain,states,mapped,only=key)
    return ex.single_result(chain,states,result[key],near,raw,z,dist,correct_old,
                            'pamf_seven_whitened_ridge_v1')
