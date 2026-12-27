"""R90. Reassess group margins from the incremental change in phase evidence."""
import numpy as np

from . import scalr_rephase as core

band,loc=core.band,core.loc
NAMES=('revisit_current','revisit_history','revisit_broad','revisit_direct',
       'revisit_anchor','revisit_off','revisit')
HELD=('tight_old0','tight_joint0','tight_old1','tight_joint1')


def correct(out,cut,end,delta,old,*,require_change=True):
    """Keep the enclosing peak fixed while shifting two subgroups relative to each other."""
    if cut==end:
        return
    group=out[:,:end]
    p=group[:,:cut].argmax(1)
    q=cut+group[:,cut:].argmax(1)
    changed=delta[:,:end].argmax(1)
    active=(changed==p)|(changed==q)
    if require_change:
        active&=changed!=old[:,:end].argmax(1)
    i=np.arange(len(out))
    adjustment=active*np.tanh(delta[i,p]-delta[i,q])
    peak=group.max(1,keepdims=True)
    group[:,:cut]+=adjustment[:,None]
    group[:]=loc.center(group)+peak


def update(out,k,initial,anchor,parts,name):
    """First the arriving group, then original vs previous arrivals only."""
    if name=='revisit_anchor':
        return
    pooled,old=parts
    which=1 if name=='revisit_broad' else 0
    delta=pooled[which]-old[which]
    require=name!='revisit_direct'
    if name!='revisit_history':
        correct(out,k,out.shape[1],delta,anchor,require_change=require)
    if name!='revisit_current':
        correct(out,initial,k,delta,anchor,require_change=require)


def excluded_scores(maps,support,f):
    """Identity-excluded, ordinary kernel ridge on the narrow physical views only."""
    x=core.wave.project(f['observed_iq'])
    raw=band.gram(x,support)[0]
    results={}
    for key,op in maps.items():
        profile=core.parent.Profile(op.delays,op.window)
        phase,aligned=core.transform(x,profile,op.lags,op.template)
        g=core.kernels(phase,op.phase,raw,band.gram(aligned,op.aligned)[0],op.width)
        scores=band.normalize(core.wave.evidence(g[:4],op.coef[:4],op.bias[:4]))
        results[key.replace('near_','tight_')]=2*scores[:,0].mean(0)
    return results
