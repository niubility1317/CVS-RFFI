"""Keep identity-specific upper bounds on amendments learned from independent enrollment stages."""
import numpy as np
from .association_verifier import WIDTH,AUX,INPUT,NATIVE,encode,measure,unit,combine,gallery
from .within_clock_verifier import clock_terms,within
from .frozen_registration import RegisteredBank,STAGES

VERSION="osr-protected-cohort-c8-v1"
FIELDS=("z_id","fft","time","frequency_readout","pa","sig_a","sig_b","sig_c","equal")
METHODS=("guarded","current","birth","credit","average","negative","positive","guarded_positive",
         "diagonal","diagonal_guard","flat","flat_guard","equal","equal_guard","pa","pa_guard")
PRIMARY="guarded"


def evaluate(g,x,e):
    mean,v,f,err,extra=g
    q=unit(x[:,:NATIVE].reshape(-1,8,320)-mean)
    a=np.einsum("bwc,nkwc->bnkw",q,v,optimize=True)
    b=clock_terms(x,e,f,err,extra)[0]
    return np.column_stack([within(a[:,:,:,i],b) for i in range(8)]+[within(a.mean(3),b)])


def training(x,e):
    n=len(x)
    pos,neg=[],[]
    for j in range(5):
        for omitted in range(n):
            keep=np.arange(n)!=omitted
            model=gallery(np.delete(x[keep],j,axis=1),np.delete(e[keep],j,axis=1))
            u=evaluate(model,x[:,j],e[:,j])
            pos.append(u[keep])
            neg.append(u[omitted])
    return np.concatenate(pos),np.stack(neg)


def weights(pos,neg,n):
    a,b=pos.mean(0),neg.mean(0)
    cov=.5*(np.cov(pos.T)+np.cov(neg.T))
    diag=np.maximum(cov.diagonal(),1.e-10)
    lam=8./(8+n)
    shrink=(1.-lam)*cov[:8,:8]+lam*np.diag(diag[:8])
    w=np.zeros((len(FIELDS),5))
    w[:8,0]=np.linalg.solve(shrink,a[:8]-b[:8])
    w[:8,1]=(a[:8]-b[:8])/diag[:8]
    aggregate=cov[:8,:8].sum()
    w[:8,2]=max(0.,(a[:8]-b[:8]).sum())/max(aggregate,1.e-10)
    for i,j in ((8,3),(4,4)):
        w[i,j]=max(a[i]-b[i],0.)/diag[i]
    info=dict(n=n,positive=a.tolist(),negative=b.tolist(),scale=np.sqrt(diag).tolist(),
              shrinkage=lam,weights=w[:,0].tolist(),condition=float(np.linalg.cond(shrink)))
    return (.5*(a+b),w),info


def calibrate(values,error):
    models,logs=[],[]
    for n in STAGES:
        if n>len(values):
            break
        x,e=values[:n],error[:n]
        (center,w),info=weights(*training(x,e),n)
        models.append((n,gallery(x,e),center,w))
        logs.append(info)
    return models,dict(fields=FIELDS,stages=logs)


def rule(history):
    """History includes only stages when the candidate already existed."""
    last=history[-1]
    low=history.min(0)
    u,f=last[:,0],low[:,0]
    return np.column_stack((f,u,history[0,:,0],np.minimum(u,0.)+np.maximum(f,0.),
             history[:,:,0].mean(0),np.minimum(u,0.),np.maximum(u,0.),np.maximum(f,0.),
             last[:,1],low[:,1],last[:,2],low[:,2],last[:,3],low[:,3],last[:,4],low[:,4]))


def scores(model,x,e):
    history=np.stack([(evaluate(g,x,e)-center)@w for n,g,center,w in model])
    out=np.empty((len(x),model[-1][0],len(METHODS)))
    old=0
    for j,(n,*_) in enumerate(model):
        out[:,old:n]=rule(history[j:])[:,None,:]
        old=n
    return out


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
