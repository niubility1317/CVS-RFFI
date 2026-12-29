"""Sufficient statistics for the R243 primary rule. This is an add-on to a frozen R215 margin."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import delayed_group_verifier as full, projected_roster_verifier as projected
from .aligned_delayed_group import SPACE
from .component_agreement_verifier import BIRTH

VERSION="osr-delayed-group-compact-v1"
BEGIN=(0,)+BIRTH[:-1]


def direction(raw):
    x=np.asarray(raw,dtype=np.float64)
    require(x.ndim==2 and x.shape[1] in BIRTH and np.isfinite(x).all(),"Wrong raw score vector")
    z=x-x.mean(axis=1,keepdims=True)
    z/=z.std(axis=1,keepdims=True).clip(1.e-10)
    return projected.score(z,np.sqrt(2.*np.log(z.shape[1])))[1]


def validate(names,ids,space):
    require(bool(space) and len(names) in BIRTH and len(ids)==5*len(names)
            and len(set(names))==len(names) and len(set(ids))==len(ids),"Bad ordered support roster")


@dataclass(frozen=True)
class Snapshot:
    """Feature-space version and ordered roster must agree with the upstream proposal and margin."""
    names: tuple
    ids: tuple
    space: str
    totals: tuple
    offsets: tuple

    def __post_init__(self):
        validate(self.names,self.ids,self.space)
        require(len(self.totals)==2 and len(self.offsets)==BIRTH.index(len(self.names))+1
                and np.isfinite(self.totals+self.offsets).all() and min(self.totals)>=0.
                and (len(self.names)>6 or self.totals+self.offsets==(0.,0.,0.)),
                "Invalid compact calibration")

    @classmethod
    def initial(cls,names,ids,*,space):
        return cls(tuple(names),tuple(ids),space,(0.,0.),(0.,))

    @property
    def numeric_bytes(self):
        return 8*(2+len(self.offsets))

    def _next(self,names,ids,rows):
        n=len(self.names)
        require(n!=BIRTH[-1] and len(names)==BIRTH[BIRTH.index(n)+1] and
                tuple(names[:n])==self.names and tuple(ids[:5*n])==self.ids,
                "Registration skipped, reordered or stale")
        end=len(names)
        size=end-n
        require(rows.shape==(5*size,7) and np.isfinite(rows).all() and
                np.all(rows[:,4]==n) and np.isin(rows[:,6],[0.,1.]).all(),
                "Mismatched arrival statistics")
        selected=rows[:,6].astype(bool)
        if n==6:
            require(selected.all(),"Every initial proposal must be in the first group")
            revised=logsumexp(rows[:,5])-np.log(len(rows))
        else:
            logmass=logsumexp(rows[selected,5])
            revised=np.logaddexp(logmass,np.log(5.)+self.offsets[-1])-np.log(5+selected.sum())
        a=self.totals[0]+np.exp(rows[:,0]).sum()/n
        b=self.totals[1]+np.exp(rows[:,1]).sum()*(1.-1./n)
        current=np.log((end*a+(size-1.)*b/(1.-1./end))/(5*(end-6)*size))
        return Snapshot(tuple(names),tuple(ids),self.space,(float(a),float(b)),
                        self.offsets[:-1]+(float(revised),float(current)))

    def append(self,added,added_ids,old_scores,old_winners,*,space):
        """Use the preceding roster's outputs on approved new support, in registration order."""
        n=len(self.names)
        w=np.asarray(old_winners)
        require(space==self.space and len(added_ids)==5*len(added) and
                np.shape(old_scores)==(len(added_ids),n) and w.shape==(len(added_ids),)
                and w.dtype.kind in "ui" and np.all((w>=0)&(w<n)),"Mismatched old-model output")
        z=direction(old_scores)
        pick=z[np.arange(len(w)),w]
        rest=logsumexp(np.where(np.arange(n)==w[:,None],-np.inf,z),axis=1)-np.log(n-1.)
        lo=BEGIN[BIRTH.index(n)]
        last=logsumexp(z[:,lo:],axis=1)-np.log(n-lo)
        # Columns 2 and 3 belong only to research controls, and do not enter this primary rule.
        zeros=np.zeros(len(w))
        rows=np.column_stack((pick,rest,zeros,zeros,np.full(len(w),n),last,w>=lo))
        return self._next(self.names+tuple(added),self.ids+tuple(added_ids),rows)

    def roster_for(self,name):
        require(name in self.names,"Unregistered nominee")
        n=next(n for n in BIRTH if n>self.names.index(name))
        return self.names[:n]

    def verify(self,margin,name,raw_scores,*,roster,space):
        """raw_scores comes from the nominee's birth roster, margin from the current R215 scorer."""
        required=self.roster_for(name)
        n=len(required)
        require(space==self.space and tuple(roster)==required and np.shape(raw_scores)==(n,)
                and np.isfinite(margin),"Mismatched birth roster or feature space")
        log_l=direction(np.asarray(raw_scores)[None])[0]
        i=BIRTH.index(n)
        term=logsumexp(log_l[BEGIN[i]:])-np.log(n-BEGIN[i])-self.offsets[i]
        value=float(margin if len(self.names)==6 else margin+np.tanh(.5*term))
        return dict(candidate=name,accepted=value>=0.,margin=value,output=name if value>=0. else None)

    def save(self,path):
        with Path(path).open("xb") as f:
            np.savez(f,version=VERSION,space=self.space,names=self.names,ids=self.ids,
                     calibration=np.array(self.totals+self.offsets,np.float64))

    @classmethod
    def load(cls,path,names,ids,*,space):
        with np.load(path,allow_pickle=False) as z:
            require(str(z["version"])==VERSION and str(z["space"])==space
                    and tuple(z["names"])==tuple(names) and tuple(z["ids"])==tuple(ids),
                    "Changed model or enrollment")
            a=z["calibration"]
            require(a.ndim==1 and a.dtype==np.float64,"Bad compact constants")
        return cls(tuple(names),tuple(ids),space,tuple(a[:2]),tuple(a[2:]))

    @classmethod
    def from_full(cls,path,names,ids,*,space,split):
        """Import R243 state only. No query file, upstream weight, or feature bank is opened."""
        names,ids=tuple(names),tuple(ids)
        validate(names,ids,space)
        with np.load(path,allow_pickle=False) as z:
            require(str(z["version"])==full.VERSION and str(z["space"])==SPACE and
                    str(z["split"])==split and tuple(z["names"])==names and tuple(z["ids"])==ids,
                    "Wrong original snapshot")
            rows=z["bias"]
        require(rows.shape==(5*(len(names)-6),7),"Incomplete old references")
        out=cls.initial(names[:6],ids[:30],space=space)
        for lo,n in zip(BIRTH,BIRTH[1:]):
            if n>len(names):
                break
            out=out._next(names[:n],ids[:5*n],rows[5*(lo-6):5*(n-6)])
        return out
