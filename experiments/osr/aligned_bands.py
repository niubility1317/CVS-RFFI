"""Equal-size neighboring WiSig tones and orthogonal within-tone field differences."""
from itertools import combinations
import sys
import numpy as np
from . import aligned_projective as base
from .aligned_projective import ACTIVE,BINS,SHAPE,paired,parent,project
from experiments.pamf_phase2_practical.io import require

SPACE=base.SPACE+"-balanced-v1"
# Each positive anchor has its reflected negative partner. Exactly three positive
# anchors move outward, so all sets have 12 bins, zero mean and mean |k| = 14.
CENTERS=BINS[ACTIVE & (BINS>0)]
NEIGHBORS={}
for outer in combinations(CENTERS,3):
    label="near_"+"".join("p" if c in outer else "m" for c in CENTERS)
    offsets=np.where(np.isin(CENTERS,outer),1,-1)
    NEIGHBORS[label]=np.isin(abs(BINS),CENTERS+offsets)
ADJACENT=np.any(list(NEIGHBORS.values()),axis=0)
MODES=("active","quiet","joint","adjacent","outside","first_last","steady_last",
       "first_steady","shared_reference","contrast","contrast_active",*NEIGHBORS)
LINKS=("joint","quiet","shared_reference","contrast")
ARMS=(("plane_margin","locked_plane")+MODES+tuple(a+"_link" for a in LINKS)
      +tuple("locked_"+a for a in LINKS))
PRIMARY="locked_contrast"


def contrasts(z):
    """The two rows are orthonormal and annihilate a common complex field."""
    a,b,c=np.moveaxis(z.astype(np.complex128),-1,0)
    return np.stack(((a-b)/np.sqrt(2.),(a+b-2.*c)/np.sqrt(6.)),axis=-1)


def representations(z):
    require(z.shape[1:]==SHAPE and np.isfinite(z).all(),"Expected paired spectra")
    full=project(z)
    other=z[:,:,~ACTIVE]
    # Shared-reference subtraction cancels the same common term but its two
    # noise components are correlated even when the original blocks are iid.
    shared=other[...,[0,2]]-other[...,1:2]
    diff=project(contrasts(z))
    return (full[:,:,ACTIVE],full[:,:,~ACTIVE],full,full[:,:,ADJACENT],
            full[:,:,~(ACTIVE|ADJACENT)],project(other[...,[0,2]]),project(other[...,1:]),
            project(other[...,:2]),project(shared),diff[:,:,~ACTIVE],diff[:,:,ACTIVE],
            *(full[:,:,mask] for mask in NEIGHBORS.values()))


def update(previous,plane,z):
    return base.update(previous,plane,z,modes=MODES,linked=LINKS,arms=ARMS)


class Model(base.Model):
    modes=MODES
    describe=staticmethod(representations)

    def deployed(self,q):
        j=MODES.index("contrast")
        x=project(contrasts(q[:,:,~ACTIVE]))
        score=base.response(self.plans[j],x)
        return (score-self.rule[0,j])/self.rule[1,j]


class Bank(base.Bank):
    verifier="aligned_bands"
    space=SPACE
    model_type=Model
    arms=ARMS
    combine=staticmethod(update)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank)
