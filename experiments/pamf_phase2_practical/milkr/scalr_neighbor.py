"""R88. Match the same physical support in a subband and the seven PAMF views."""
import numpy as np

from . import scalr_prism as prism, scalr_rephase as core

band,loc=core.band,core.loc
NAMES=('neighbor_rank','neighbor_gate','neighbor_free','neighbor_static',
       'neighbor_anchor','neighbor_off','neighbor')
HELD=('near_old0','near_joint0','near_old1','near_joint1')


def peak(matrix,y):
    """Max after multiplication, not the product of unrelated nearest records."""
    return np.stack([matrix[:,y==c].max(1) for c in range(int(y.max())+1)],axis=1)


def conditioned(op,x,latent,y):
    profile=core.parent.Profile(op.delays,op.window)
    phase,_=core.transform(x,profile,op.lags,op.template)
    ratio=abs(phase[:,None]-op.phase[None,:])/op.width
    return peak(latent/(1+ratio**2),y)


def match(raw,latent,y):
    return peak(raw,y),peak(raw*latent,y)


def update(out,k,initial,mixed,current,native,embedding,neighbors,name):
    """Use independent local evidence when a phase-based vote would be redundant."""
    physical,joint,phase=neighbors
    compare=name!='neighbor_free'
    if name!='neighbor_rank':
        i=np.arange(len(out))
        p=out[:,:k].argmax(1)
        q=k+out[:,k:].argmax(1)
        v=joint.argmax(1)
        # An old-class bonus needs a local counterexample to the current winner.
        protect=(v==p)&(v!=current.argmax(1))
        if compare:
            protect&=v!=phase.argmax(1)
        active=((v==p)|(v==q))&((p>=initial)|protect)
        s=band.normalize(joint)
        out[:,:k]+=(np.tanh(s[i,p]-s[i,q])*active)[:,None]
    if name!='neighbor_gate':
        for lo,hi in ((0,initial),(initial,k),(k,out.shape[1])):
            if lo==hi or (lo==0 and name=='neighbor_off'):
                continue
            part=slice(lo,hi)
            group=out[:,part]
            candidate=physical[:,part].argmax(1)
            label=embedding[:,part].argmax(1)
            active=(label!=current[:,part].argmax(1))&(
                (candidate==label)|(candidate==native[:,part].argmin(1))|(candidate==mixed[:,part].argmax(1)))
            if compare:
                active&=candidate!=phase[:,part].argmax(1)
            add=band.normalize(physical[:,part])*active[:,None]
            group[:]=loc.center(group+add)+group.max(1,keepdims=True)
    return out


def exclusions(h,wave):
    """Two evaluation-only fold pairs. The class bank is identical on both sides."""
    y=h.y
    old=y<h.features['teacher_probs'].shape[1]
    raw=band.gram(wave.support,wave.support)[0]
    maps={}
    for fold in range(2):
        keep=~(old&(y%2==fold))
        for side,mask in [('old',keep&old),('joint',keep)]:
            maps[f'near_{side}{fold}']=core.Adaptation.fit(wave.support,y,raw,mask,None)
    return maps


def excluded_scores(h,maps,f):
    # Uniform frozen branches ensure the held identity never contributes to view weights.
    x=core.wave.project(f['observed_iq'])
    latent=loc.affinity(prism.pamf(f),prism.pamf(h.features)).mean(0)
    return {name:conditioned(op,x,latent,h.y) for name,op in maps.items()}
