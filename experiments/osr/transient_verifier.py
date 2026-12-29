"""Use membership evidence once, after computing the identity-only history."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import error_selection_verifier as source
from .error_selection_verifier import shot,prev,base,MODES,LINKS,POLICIES,nominate

HISTORY=("review","floor")
ADJUST=("selected","member","separate")
WAYS=("snapshot","credit","debit","veto")
RULES=tuple("_".join((mode,link,way,change))
            for mode in HISTORY for link in LINKS for way in WAYS for change in ADJUST)
CONTROL=source.prev.ARMS+("h_conjugate","shot_out","shot_natural","shot_forced","shot_both","shot_hard")+tuple(
    "_".join((mode,link,k)) for mode in POLICIES for link in LINKS
    for k in ("none","out","selected","member","separate","arrival"))
ARMS=CONTROL+RULES
PRIMARY="review_direct_snapshot_selected"
# These rules use the exact R180 fitted state, without an extra fitting step.
SPACE="osr-membership-transient-v1"


def combine(anchor,live,augmented,way):
    delta=augmented-live
    if way=="snapshot":
        return anchor+delta
    if way=="credit":
        return anchor+np.maximum(delta,0.)
    if way=="debit":
        return anchor+np.minimum(delta,0.)
    require(way=="veto","Unknown decision combination")
    return np.minimum(anchor,augmented)


def compose(name,fetch):
    mode,link,way,change=name.split("_")
    return combine(fetch(mode+"_"+link+"_out"),fetch("live_"+link+"_out"),
                   fetch("live_"+link+"_"+change),way)


def readout(table):
    require(table.ndim==3 and table.shape[2]==len(source.ARMS)
            and np.isfinite(table).all(),"Invalid all-name table")
    fetch=lambda k:table[:,:,source.ARMS.index(k)]
    result=np.stack([fetch(k) for k in CONTROL]+[compose(k,fetch) for k in RULES],axis=-1)
    require(np.isfinite(result).all(),"Invalid transient output")
    return result


class Bank(source.Bank):
    """Register as R180. Compute the current-only adjustment on a nominated identity."""
    def verify(self,name,frames,*,space,arm=PRIMARY,probe=None):
        if arm not in RULES:
            require(arm in CONTROL,"Unexpected transient rule")
            return super().verify(name,frames,space=space,arm=arm,probe=probe)
        require(space and space==self.space and name in self.names and
                probe is not None and probe.shape==(16,320),"Wrong state, claim or probe")
        mode,link,way,change=arm.split("_")
        j=self.names.index(name)
        l=LINKS.index(link)
        k=self.kinds.index("out")
        old=0
        anchor=None
        for n,cut,frame in zip(self.sizes,self.cuts,frames,strict=True):
            if j<n:
                z,c,r=frame
                require(z.shape==(6,n) and c.shape==r.shape==(n,),"Invalid response fields")
                lr=self.evidence(z[None],None,old,cut)[:,:,2]
                _,now,gate=shot.local(c[None],r[None],lr,cut,*self.scores(self.raw[n],probe[None],z[None],cut))
                live=now[0,j,l,k]
                anchor=live if anchor is None else shot.scale.revise(mode,anchor,live,gate[0,j,k])
                augmented=now[0,j,l,self.kinds.index(change)]
            old=n
        require(anchor is not None,"Name unavailable")
        score=combine(anchor,live,augmented,way)
        require(np.isfinite(score),"Nonfinite current-only adjustment")
        return dict(candidate=name,margin=float(score),accepted=bool(score>=0),output=name if score>=0 else None)
