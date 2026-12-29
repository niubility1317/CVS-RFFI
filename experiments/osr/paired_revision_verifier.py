"""Compare errors of the same support omissions before and after a new enrollment."""
import numpy as np
from . import protected_cohort_verifier as guard,matched_selection_verifier as match
from .association_verifier import WIDTH,AUX,INPUT,encode,measure,combine
from .frozen_registration import RegisteredBank

VERSION="osr-paired-revision-c8-v1"
METHODS=("stable","paired","now","uncertain","independent","unanimous","weakest","median",
         "guarded","split","guard_variance","conditional_variance","direct","gap","released","debt")
PRIMARY="stable"
calibrate=match.calibrate


def components(model,x,e):
    states,refs,heads=model
    guard_base,guard_probes,condition,condition_probes=[],[],[],[]
    for (n,bank,center,w),(folds,mu,sd),head in zip(states,refs,[None,*heads],strict=True):
        guard_base.append(((guard.evaluate(bank,x,e)-center)@w)[:,0])
        local,terms=[],[]
        for kernel,library in folds:
            z=guard.evaluate(library,x,e)
            local.append(((z-center)@w)[:,0])
            if head is not None:
                c,t,full,_=match.select(match.views.likelihood(kernel,x)[0][:,1:])
                terms.append(np.column_stack((c,z[:,-1],t,full)))
        guard_probes.append(np.stack(local))
        if head is None:
            condition.append(np.zeros(len(x)))
            condition_probes.append(np.zeros((5,len(x))))
        else:
            condition.append(match.evaluate(head,(sum(terms)/5.-mu)/sd)[:,0])
            condition_probes.append(np.stack([match.evaluate(head,(a-mu)/sd)[:,0] for a in terms]))
    return tuple(np.stack(v) for v in (guard_base,condition,guard_probes,condition_probes))


def sensitivity(values):
    """A five-group delete-one sensitivity with the fitted discriminants held fixed."""
    return np.sqrt(.8*np.square(values-values.mean(1,keepdims=True)).sum(1))


def revision(g,l,gp,lp):
    h=g+l
    probe=gp+lp
    change=probe[-1:]-probe
    delta=h[-1:]-h
    se=sensitivity(change)
    marginal=sensitivity(probe)
    alone=np.hypot(marginal,marginal[-1:])
    def relax(increment):
        movement=np.minimum(np.maximum(delta,0.),np.maximum(increment,0.))
        return (h+movement).min(0)
    stable=relax(delta-se)
    lower=h.min(0)
    upper=h[-1]
    return np.column_stack((stable,lower,upper,relax(se),relax(delta-alone),
        relax(delta*(change.min(1)>0)),relax(change.min(1)),relax(np.median(change,axis=1)),
        g.min(0),g.min(0)+l.min(0),relax(delta-sensitivity(gp[-1:]-gp)),
        relax(delta-sensitivity(lp[-1:]-lp)),relax(change.mean(1)-se),
        upper-lower,stable-lower,upper-stable))


def scores(model,x,e):
    states=model[0]
    terms=components(model,x,e)
    result=np.empty((len(x),states[-1][0],len(METHODS)))
    old=0
    for j,(n,*_) in enumerate(states):
        result[:,old:n]=revision(*(v[j:] for v in terms))[:,None]
        old=n
    return result


class Bank(RegisteredBank):
    version,methods,primary=VERSION,METHODS,PRIMARY
    input_shape,width,aux=INPUT,WIDTH,AUX
    measure=staticmethod(measure)
    calibrate=staticmethod(calibrate)
    scores=staticmethod(scores)
    combine=staticmethod(combine)
