"""Keep only joint conditions observed at an actual enrollment, never a mix of different dates."""
import numpy as np
from . import protected_cohort_verifier as guard, matched_selection_verifier as match
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine
from .frozen_registration import RegisteredBank

VERSION="osr-joint-enrollment-history-c8-v1"
METHODS=("paired","split","guarded","birth","live","now","at_birth","guard_live",
         "negative","positive","marginal","shared","joint","privileged","last_guard","last_condition")
PRIMARY="paired"
calibrate=match.calibrate


def fold(g,z):
    # g and z use the same stage index. The suffix starts at this name's own enrollment.
    q=g.min(0)
    r,m,j,s,p,_=np.moveaxis(z,2,0)
    paired=(g+r).min(0)
    return np.column_stack((paired,q+r.min(0),q,q+r[0],q+r[-1],g[-1]+r[-1],
                            g[0]+r[0],g[-1]+r[0],(g+np.minimum(r,0.)).min(0),
                            (g+np.maximum(r,0.)).min(0),(g+m).min(0),(g+s).min(0),
                            (g+j).min(0),(g+p).min(0),g[-1],r[-1]))


def scores(model,x,e):
    states,refs,heads=model
    guards=np.stack([((guard.evaluate(a,x,e)-center)@w)[:,0] for n,a,center,w in states])
    changes=[np.zeros((len(x),6))]
    for (models,mu,sd),head in zip(refs[1:],heads,strict=True):
        t=sum(match.readout(v,x,e)[0] for v in models)/5.
        changes.append(match.evaluate(head,(t-mu)/sd))
    changes=np.stack(changes)
    out=np.empty((len(x),states[-1][0],len(METHODS)))
    start=0
    for i,(n,*_) in enumerate(states):
        out[:,start:n]=fold(guards[i:],changes[i:])[:,None]
        start=n
    return out


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
