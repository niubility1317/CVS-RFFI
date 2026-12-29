"""Packet-specific selection bias estimated by sequential conditional choice models."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import enrollment_selection_verifier as ref
from .enrollment_selection_verifier import shot,prev,base,MODES,LINKS,POLICIES,nominate

SPACE="osr-selection-choice-v1"
KINDS=("soft","full","prior","lagged","maxmean","centered","full_centered","capped",
       "tilt","calibrated","paired","view","mixed","fullmix","none")
RULES=tuple(a+"_"+b+"_"+k for a in POLICIES for b in LINKS for k in KINDS)
AUX=("h_conjugate",)+tuple("shot_"+k for k in KINDS[:-1])+("shot_log_ratio","shot_location","shot_correlation")
ARMS=prev.ARMS+AUX+RULES
PRIMARY="review_direct_soft"


def design(location,ratio):
    raw=np.stack((location,ratio),axis=-1)
    centered=raw-raw.mean(1,keepdims=True)
    rms=np.sqrt(np.mean(centered**2,axis=1,keepdims=True))
    return np.divide(centered,rms,out=np.zeros_like(centered),where=rms>1.e-10)


def logp(x,w):
    s=x@w
    return s-logsumexp(s,axis=1,keepdims=True)


def derivatives(x,y,w,center,precision):
    """Device-averaged conditional log loss with a Gaussian prior from the last update."""
    lp=logp(x,w)
    p=np.exp(lp)
    i=np.arange(len(y))
    dw=w-center
    loss=.5*dw@precision@dw-lp[i,y].sum()/5.
    avg=(p[:,:,None]*x).sum(1)
    grad=precision@dw+(avg-x[i,y]).sum(0)/5.
    z=x-avg[:,None,:]
    hess=precision+np.einsum("qji,qjl,qj->il",z,z,p)/5.
    return loss,grad,hess


def advance(x,y,center,precision):
    w=center.copy()
    for _ in range(32):
        value,grad,hess=derivatives(x,y,w,center,precision)
        if np.linalg.norm(grad)<1.e-7:
            return w,hess
        step=np.linalg.solve(hess,grad)
        for fraction in .5**np.arange(24):
            candidate=w-fraction*step
            if derivatives(x,y,candidate,center,precision)[0]<=value-1.e-4*fraction*(grad@step):
                w=candidate
                break
        else:
            raise ValueError("No descent in conditional choice update")
    raise ValueError("Conditional choice update did not converge")


def expected(lp,ratio):
    return np.sum(np.exp(lp)*(ratio-ratio.mean(1,keepdims=True)),axis=1)


def observe(x,y,ratio,w):
    lp=logp(x,w)
    truth=ratio[np.arange(len(y)),y]-ratio.mean(1)
    bias=expected(lp,ratio)
    return dict(loss=float(-lp[np.arange(len(y)),y].mean()),hit=float(ref.proxy(lp)[np.arange(len(y)),y].mean()),
                expected=float(bias.mean()),observed=float(truth.mean()),
                mae=float(np.abs(truth-bias).mean()),rmse=float(np.sqrt(np.mean((truth-bias)**2))))


def choices(raw,old_raw,winners,prior):
    # Each state has a two-coordinate mode and its 2 by 2 observed precision.
    n=len(raw)
    initial=np.array([[1.,0.],[1.,0.],[0.,1.]])
    states=np.stack((initial,initial)) if prior is None else prior[35:39].reshape(2,3,2).copy()
    previous=states[0,0].copy()
    before={}
    if old_raw is not None:
        old=len(old_raw)
        s=shot.packed(old_raw.reshape(-1,16,320))
        q=shot.packed(raw[old:].reshape(-1,16,320))
        r,mu,_=shot.measurements(q@s.swapaxes(1,2),s@s.swapaxes(1,2),5)
        y=r[:,:,0]
        X=design(mu,y)
        before["prior"]=observe(X,winners,y,initial[0])
        for i,key in enumerate(("soft","full")):
            features=X.copy()
            if i==0:
                features[:,:,1]=0.
            state=states[i]
            before[key]=observe(features,winners,y,state[0])
            # Store only posterior mode and precision, never earlier per-probe rows.
            coeff,P=advance(features,winners,state[0],state[1:])
            state[0]=coeff
            state[1:]=P
    _,neg=shot.trials(raw)
    trials=neg.reshape(n*5,n-1,-1)
    X=design(trials[:,:,0],trials[:,:,1])
    level=[float(expected(logp(X,x[0]),trials[:,:,1]).mean()) for x in states]
    values=np.r_[states.ravel(),previous,level,0.,0.]
    report=dict(before=before,previous=previous.tolist(),soft=states[0,0].tolist(),
                full=states[1,0].tolist(),support_level=level)
    return values.reshape(6,3),report


def corrections(mu,y,cut):
    x=design(mu,y)
    soft=logp(x,cut[35:41].ravel()[:2])
    full=logp(x,cut[35:41].ravel()[6:8])
    b,c=expected(soft,y),expected(full,y)
    prior=expected(logp(x,np.array([1.,0.])),y)
    lag=expected(logp(x,cut[39,:2]),y)
    mx=(ref.proxy(mu)*(y-y.mean(1,keepdims=True))).sum(1)
    center=cut[16,0]
    mean_soft,mean_full=cut[35:41].ravel()[14:16]
    scales=cut[10:15].ravel()[:8].reshape(2,4)[:,0]
    cap=np.minimum(b,scales[0]-scales[1])
    offsets=np.stack((b,c,prior,lag,mx,b-mean_soft+center,c-mean_full+center,cap),axis=1)
    return offsets,full+np.log(y.shape[1])


def contrasts(x,q,z,cut):
    original,detail=ref.contrasts(x,q,z,cut[:35])
    y=detail[:,:,0]
    offsets,tilt=corrections(detail[:,:,1],y,cut)
    scales=cut[10:15].ravel()[:8].reshape(2,4)[:,0]
    estimates=np.broadcast_to(scales[:,None,None,None],(2,len(y),1,offsets.shape[1])).copy()
    estimates[1]+=offsets[:,None,:]
    terms=shot.spread_lr(y[:,:,None],estimates,len(x),5)
    calibrated,raw,views=(original[:,:,ref.KINDS.index(k)] for k in ("calibrated","paired","view"))
    rest=np.stack((raw-tilt,calibrated,raw,views,.5*(terms[:,:,0]+views),
                   .5*(terms[:,:,1]+views),np.zeros_like(raw)),axis=-1)
    return np.concatenate((terms,rest),axis=-1),detail


class Bank(ref.Bank):
    version=SPACE
    shape=(41,3)
    rules=prev.RULES+RULES
    arms=ARMS
    kinds=KINDS
    scores=staticmethod(contrasts)

    def fit(self,K,old):
        state,stats=super().fit(K,old)
        n=K.shape[1]//5
        extra,report=choices(self.raw[n],self.raw[old] if old else None,
                             self._incoming,self.cuts[-1] if old else None)
        cut=np.vstack((state,extra))
        require(cut.shape==Bank.shape and np.isfinite(cut).all(),"Invalid conditional choice model")
        return cut,dict(**stats,choice=report)

    def verify(self,name,frames,*,space,arm=PRIMARY,probe=None):
        return super().verify(name,frames,space=space,arm=arm,probe=probe)
