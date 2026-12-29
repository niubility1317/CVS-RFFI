"""Correct the impostor reference for selection using pre-enrollment nominations only."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import shot_spread_verifier as shot,view_conditional_verifier as view
from .shot_spread_verifier import prev,base,MODES,LINKS,POLICIES
from .r88_enrollment import nominate

SPACE="osr-offline-enrollment-selection-v1"
KINDS=("calibrated","proxy","actual","latest","lagged","paired","mean","mean_calibrated",
       "view","mixed","raw_mix","proxy_mix","none")
RULES=tuple(a+"_"+b+"_"+k for a in POLICIES for b in LINKS for k in KINDS)
AUX=("h_conjugate",)+tuple("shot_"+k for k in KINDS[:-1])+("shot_log_ratio","shot_location","shot_correlation")
ARMS=prev.ARMS+AUX+RULES
PRIMARY="review_direct_calibrated"


def proxy(x):
    """Uniform tie handling for a probe's most similar support-mean proposal."""
    best=x==x.max(1,keepdims=True)
    return best/best.sum(1,keepdims=True)


def statistics(raw,old_raw,picks,previous):
    n=len(raw)
    old=0 if old_raw is None else len(old_raw)
    _,uniform=shot.trials(raw)
    trial=uniform.reshape(n*5,n-1,-1)
    d=trial[:,:,1]-trial[:,:,1].mean(1,keepdims=True)
    baseline=float((proxy(trial[:,:,0])*d).sum(1).mean())
    count,observed,model=previous
    require(count==max(0,old-6),"Old enrollment count mismatch")
    lagged=baseline+(observed-model)/(1.+count)
    info=dict(proxy=baseline,devices=int(count),incoming=0)
    if old:
        # The new samples are still foreign to this immutable earlier reference.
        s=shot.packed(old_raw.reshape(-1,16,320))
        q=shot.packed(raw[old:].reshape(-1,16,320))
        r,x,_=shot.measurements(q@s.swapaxes(1,2),s@s.swapaxes(1,2),5)
        lift=r[:,:,0]-r[:,:,0].mean(1,keepdims=True)
        selected=lift[np.arange(len(q[0])),picks].reshape(n-old,5).mean(1)
        simulated=(lift*proxy(x)).sum(1).reshape(n-old,5).mean(1)
        latest=float(selected.mean())
        count+=n-old
        observed+=selected.sum()
        model+=simulated.sum()
        info.update(incoming=n-old,devices=int(count),observed=latest,
                    simulated=float(simulated.mean()),device_sd=float(selected.std()),
                    winner_agreement=float(proxy(x)[np.arange(len(picks)),picks].mean()))
    else:
        latest=baseline
    correction=baseline+(observed-model)/(1.+count)
    actual=observed/count if count else baseline
    offsets=np.array([correction,baseline,actual,latest,lagged,0.])
    info.update(offsets=offsets.tolist())
    return np.array([count,observed,model]),offsets,info


def contrasts(x,q,z,cut):
    n=len(x)
    original,detail=shot.shot_scores(x,q,cut[:15])
    base_scales=cut[10:15].ravel()[:8].reshape(2,4)[:,0]
    offsets=cut[16:18].ravel()
    estimates=np.broadcast_to(base_scales[:,None],(2,len(offsets))).copy()
    estimates[1]+=offsets
    terms=shot.spread_lr(detail[:,:,:1],estimates,n,5)
    raw=original[:,:,0]
    mean=original[:,:,5]
    v=np.concatenate((z.transpose(0,2,1),np.ones((len(z),z.shape[2],1))),axis=-1)
    matrix=cut[18:].ravel()[:49].reshape(7,7)
    extra=np.einsum("bni,ij,bnj->bn",v,matrix,v,optimize=True)
    calibrated,estimated=terms[:,:,0],terms[:,:,1]
    rest=np.stack((mean,mean+calibrated,extra,.5*(extra+calibrated),
                   .5*(extra+raw),.5*(extra+estimated),np.zeros_like(raw)),axis=-1)
    return np.concatenate((terms,rest),axis=-1),detail


class Bank(shot.Bank):
    version=SPACE
    shape=(35,3)
    rules=prev.RULES+RULES
    arms=ARMS
    kinds=KINDS
    scores=staticmethod(contrasts)

    def register(self,K,names,ids,*,space,proposals=None):
        old,n=len(self.names),len(names)
        if old:
            require(isinstance(proposals,np.ndarray) and proposals.dtype.kind in "iu"
                    and proposals.shape==(5*(n-old),) and (proposals>=0).all() and (proposals<old).all(),
                    "Need one old-gallery proposal for every arriving support")
        else:
            require(proposals is None and n==6,"No earlier gallery for the six initial devices")
        self._incoming=proposals
        try:
            return super().register(K,names,ids,space=space)
        finally:
            del self._incoming

    def fit(self,K,old):
        state,info=super().fit(K,old)
        n=K.shape[1]//5
        prior=self.cuts[-1][15].copy() if old else np.zeros(3)
        totals,offsets,report=statistics(self.raw[n],self.raw[old] if old else None,self._incoming,prior)
        a,_,_,b=view.sel.observations(K,old)
        extra=view.forms(view.sel.population(a),view.sel.population(b),state[2:8,2],6./(6.+n))[0]
        cut=np.vstack((state,totals,offsets.reshape(2,3),np.r_[extra.ravel(),0.,0.].reshape(-1,3)))
        require(cut.shape==Bank.shape and np.isfinite(cut).all(),"Invalid selection state")
        return cut,dict(**info,selection=report)

    def verify(self,name,frames,*,space,arm=PRIMARY,probe=None):
        return super().verify(name,frames,space=space,arm=arm,probe=probe)
