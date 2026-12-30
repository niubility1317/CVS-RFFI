"""R243 PAGR-only verification using current-packet prefix scores from the R117 pass."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from .io import require
from .scalr_paired_handoff import candidates
from .scalr_single_packet import POLICIES, Snapshot, nominations


BIRTH=(6,11,16,26)
RUN='20261230-phase2-osr-aligned-wisig-s2026092701-r243'


def offsets(bias, size, core):
    if size not in BIRTH or bias.shape != (5*(size-6),7) or not np.isfinite(bias).all():
        raise ValueError('Invalid arrival statistics')
    # Every row records the *previous* roster size of the old-library proposal.
    counts=np.repeat(BIRTH[:BIRTH.index(size)],5*np.diff(BIRTH[:BIRTH.index(size)+1]))
    if not np.array_equal(bias[:,4],counts):
        raise ValueError('The delay history is from a different roster')
    result=[]
    old=0
    for n in BIRTH:
        if n==size:
            result.append(float(core.transport.bias(bias[:,:5],n,n-old)[0]))
            return tuple(result)
        result.append(float(core.correction(bias,n)[0]))
        old=n


def apply(prefixes, correction, margin, project):
    """Locked delayed-group column. Its other five diagnostic channels are not consumed."""
    size=len(margin)
    if (size not in BIRTH or len(prefixes)!=len(correction) or len(prefixes)!=1+BIRTH.index(size)
            or margin.shape!=(size,) or not np.isfinite(margin).all()):
        raise ValueError('Need one score vector per enrolled cohort')
    scores=margin.copy()
    old=0
    for n,raw,shift in zip(BIRTH[:len(correction)],prefixes,correction,strict=True):
        if raw.shape!=(1,n) or not np.isfinite(raw).all():
            raise ValueError('Expected one packet in historical class order')
        if n==size==6:
            # There have been no arrivals to calibrate the first cohort.
            return scores
        x=np.asarray(raw,dtype=float)
        normalized=(x-x.mean(1,keepdims=True))/x.std(1,keepdims=True).clip(1.e-10)
        _,named=project(normalized,np.sqrt(2.*np.log(n)))
        value=logsumexp(named[0,old:n])-np.log(n-old)-shift
        scores[old:n]+=np.tanh(.5*value)
        old=n
    require(np.isfinite(scores).all(),'Nonfinite delayed score')
    return scores


@dataclass(frozen=True)
class DelayedSnapshot:
    common: Snapshot
    correction: tuple
    bias: np.ndarray

    @classmethod
    def load(cls,front,cfg,home,n):
        from experiments.osr import delayed_group_verifier as core
        snap=Snapshot.load(front,cfg,home,n,cached=True)
        size=n+6
        folder=Path(home)/RUN/'osr'
        with np.load(folder/f'state-{size}.npz',allow_pickle=False) as z:
            require(str(z['space'])=='aligned-delayed-group-v1' and str(z['version'])==core.VERSION
                    and str(z['split'])==snap.sid and tuple(z['names'])==tuple(snap.verifier.names)
                    and tuple(z['ids'])==tuple(snap.verifier.ids),'R243 identity or enrollment mismatch')
            bias=z['bias']
        return cls(snap,offsets(bias,size,core),bias)

    def evaluate(self,payload):
        from experiments.osr.shared_readout_verifier import RULES
        from experiments.osr import delayed_group_verifier as core
        snap=self.common
        (a,b),other=payload
        prefixes=[]
        start=perf_counter()
        item=candidates(snap.classifier,a,b,raw_prefixes=prefixes)
        classified=perf_counter()
        cols=snap.verifier.block(*other,space=snap.verifier.space)
        baseline=cols[0,:,RULES.index('locked_history_paired')].astype(float)
        checked=perf_counter()
        delayed=apply(prefixes,self.correction,baseline,core.policy.projected.score)
        enhanced=perf_counter()
        scores={'R220':baseline,'R243':delayed}
        result={tag:nominations(item,value,snap.verifier.names,snap.sid) for tag,value in scores.items()}
        cost=dict(classify=classified-start,verify=checked-classified,adjust=enhanced-checked,
                  nominate=perf_counter()-enhanced)
        return result,item,scores,cost,prefixes

    def predict_one(self,iq,*,method='hold_consensus',gate='R243'):
        if method not in POLICIES or gate not in ('R220','R243'):
            raise ValueError('Unsupported verification policy')
        result,item,scores,_,_=self.evaluate(self.common.frontend.extract(iq))
        j,margin=result[gate][method]
        name=self.common.verifier.names[j]
        return dict(accepted=margin>=0,identity=name if margin>=0 else None,candidate=name,
                    membership_score=margin,identity_score=float(scores[gate][j]),raw=item['raw_winner'],
                    method=method,gate=gate,classes=item['classes'],coordinate_version=item['coordinate_version'])
