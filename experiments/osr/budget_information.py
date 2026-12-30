"""Conditional information of two carrier estimates with explicit measurement uncertainty."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
import sys
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from .budget_interface import STAGES,FIRST,POSITION,panel,check,published,original
from . import budget_temporal as previous,budget_replay as replay,budget_oob as oob
from . import budget_quotient as field,carrier_verifier as carrier
from .budget_propensity import SOURCE

PRIMARY='calibrated_gain'
ARMS=(PRIMARY,'agreement','increment','native','fixed','joint','mixture','soft_shrink',
      'template','no_physics','field','static','anchor_lr')
VERSION='block-conditional-information-v1'
DETECTORS={FIRST:'20261230-phase2-osr-budget-wisig-s2026092701-r267',
           '20261230-phase2-osr-budget-wisig-s2026092701-r246':'20261230-phase2-osr-budget-wisig-s2026092701-r268'}


def posterior_scale(scores,y):
    centered=scores-scores.mean(1,keepdims=True)
    norm=np.sqrt(np.mean(centered**2)).clip(1.e-6)
    a=centered/norm
    target=a[np.arange(len(y)),y]
    def loss(beta):
        return (logsumexp(a*beta,axis=1)-beta*target).mean()+.5*beta**2/len(y)
    opt=minimize_scalar(loss,bounds=(0.,np.sqrt(len(y))),method='bounded')
    require(opt.success,'Unavailable conditional calibration')
    return opt.x/norm


def consistency(logit,density):
    """Log overlap relative to two uniformly and independently assigned names."""
    require(logit.shape==density.shape and logit.ndim==2,'Unmatched class scores')
    return (logsumexp(logit+density,axis=1)-logsumexp(logit,axis=1)
            -logsumexp(density,axis=1)+np.log(logit.shape[1]))


def predictive(ref,y,e,noise,column):
    # The t4 density uses variance v. Its log normalizing factor across records matters.
    v=(2*noise[0]+noise[1]*(e[:,None,None]+ref[None,:,:,2])).clip(1.e-14)
    diff=(y[:,None,None]-ref[None,:,:,column])**2
    lp=-.5*np.log(v)-2.5*np.log1p(.5*diff/v)
    return logsumexp(lp,axis=2)-np.log(ref.shape[1])


def scale_bank(values):
    q=values.reshape(-1,20,4)
    fitted=[]
    for j in range(2):
        params,within,_=carrier.fit_noise(q[:,:,j],q[:,:,2])
        fitted.append(params)
        if j==0:
            fitted.append([within,0.])
    return np.array(fitted)


def information(parameters,reference,values,margins):
    beta,noise=parameters
    n=margins.shape[1]
    require(reference.shape==(n*20,4) and margins.shape==(len(values),n,4),'Wrong enrollment order')
    q=reference.reshape(n,20,4)
    out=[]
    for b in range(4):
        s=np.delete(margins,b,axis=2)
        ll=beta*(s.mean(2)-s.std(2,ddof=1)/np.sqrt(3.))
        g=q[:,np.arange(20)//5!=b]
        signals=[]
        for k,j in enumerate((0,0,1)):
            phi=predictive(g,values[:,j],values[:,2],noise[k],j)
            signals.append(consistency(ll,phi))
        out.append(np.stack(signals,axis=1))
    return np.mean(out,axis=0)


@dataclass(frozen=True)
class Model:
    template: tuple
    original: tuple
    beta: float
    noise: np.ndarray

    @classmethod
    def from_files(cls,source,file,snap,sid):
        with np.load(source,allow_pickle=False) as f:
            require(tuple(f['ids'])==snap.ids and tuple(f['names'])==snap.names and
                    str(f['sid'])==sid and str(f['version'])==field.VERSION,'Wrong physical verifier')
            template=tuple(f[f'x{i}'] for i in range(4))
            params=tuple(f[f'w{i}'] for i in range(7))
        with np.load(file,allow_pickle=False) as f:
            require(tuple(f['ids'])==snap.ids and str(f['version'])==VERSION and str(f['sid'])==sid,
                    'Wrong frequency calibration')
            return cls(template,params,float(f['beta']),f['noise'])

    def estimate(self,signal,t):
        previous_gain=field.estimated(signal,self.template,t,self.original)[:,0]
        responses=information((self.beta,self.noise),self.template[-1],signal[-1],t.sum(3))
        return np.column_stack((previous_gain,responses))


def combine(past,t,ep,correction,p,a,base):
    prior=previous.lower(t.sum(3))+np.tanh(.5*ep[:,None])
    old,joint,fixed,native=correction.T
    z=np.tanh(.5*old)
    shift=np.tanh(.5*(joint-fixed))
    variants=np.column_stack((z+shift,np.tanh(.5*joint),np.tanh(.5*(joint-native)),
                    np.tanh(.5*native),np.tanh(.5*fixed),z+np.tanh(.5*joint),
                    .5*(z+np.tanh(.5*joint)),np.tanh(.5*(old+joint-fixed)),
                    z,np.zeros(len(z)),z))
    scores=prior[:,:,None]+variants[:,None]
    if past is not None:
        scores[:,:past.shape[1]]=np.minimum(scores[:,:past.shape[1]],past)
    result=scores.max(1)
    result[:,ARMS.index('template')]=scores[np.arange(len(p)),p,0]
    final=np.column_stack((result,base,result[:,0]))
    require(len(a)==len(p) and np.isfinite(final).all() and final.shape==(len(p),len(ARMS)),
            'Unexpected scores')
    return scores,final

def load_inputs(root,c):
    require(c['calibration_run']==SOURCE[panel(c)] and c['detector_run']==DETECTORS[panel(c)],
            'Mismatched calibration or field run')
    cal=root.parent/c['calibration_run']/'osr'
    origin=root.parent/c['detector_run']/'osr'
    for src in (cal,origin):
        meta=read(src/'complete.json')
        require(meta['run']==src.parent.name and meta['space']==POSITION and meta['upstream']==panel(c)
                and meta['base']==c['block_run'] and [r['sid'] for r in meta['stages']]==c['splits'],
                'Changed verification basis')
    return cal,origin


def calibrate(out,cal,origin,snapshots):
    models=[]
    last=0
    for state,row in snapshots:
        tic=perf_counter()
        n,sid=row['n'],row['sid']
        probe,_=oob.merge(cal,n,sid,state.ids,last)
        x=probe.sum(3)
        beta=posterior_scale(x.mean(2)-x.std(2,ddof=1)/np.sqrt(3.),np.arange(len(x))//20)
        source=origin/f'fields-{n}.npz'
        with np.load(source,allow_pickle=False) as f:
            require(tuple(f['ids'])==state.ids and str(f['sid'])==sid,'Wrong field template')
            noise=scale_bank(f['x3'])
        file=out/f'cal-{n}.npz'
        with file.open('xb') as f:
            np.savez(f,sid=sid,ids=state.ids,beta=beta,noise=noise,version=VERSION)
        models.append(Model.from_files(source,file,state,sid))
        row.update(beta=float(beta),noise=noise.tolist(),fit_s=perf_counter()-tic)
        row['detector_bytes']+=file.stat().st_size
        last=n
    return models


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_information','Unknown input')
    d,paths=previous.frozen(root,c)
    cal,origin=load_inputs(root,c)
    replay.device(c,rt,published(rt['project'],c,'scalr_pooled_run'))
    out=root/path
    out.mkdir()
    snapshots=previous.enroll(root,c,out,paths)
    models=calibrate(out,cal,origin,snapshots)
    print('FREQUENCY_NOISE_FROZEN',flush=True)
    cap,_=original(root.parent)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        require(set(f)=={'iq','ids'},'Unexpected query fields')
        keys,iq=f['ids'],f['iq']
    measured=field.measure(iq)
    history=None
    for info,model in zip(previous.inputs(root,c,snapshots,d,paths),models,strict=True):
        stage,row,ids,table,p,a,base,ep=info
        require(np.array_equal(keys,ids),'Unmatched inputs')
        tic=perf_counter()
        single=model.estimate(field.measure(iq[:1]),table[:1])
        mid=perf_counter()
        inc=np.concatenate([model.estimate(tuple(v[j:j+64] for v in measured),table[j:j+64])
                            for j in range(0,len(ids),64)])
        history,result=combine(history,table,ep,inc,p,a,base)
        row.update(B1_detector_s=mid-tic,detector_s=perf_counter()-mid)
        require(np.allclose(inc[:1],single,atol=1.e-6,rtol=1.e-6),'Cross-packet coupling')
        n=row['n']
        with np.load(origin/f'pred-{n}.npz',allow_pickle=False) as f:
            require(np.array_equal(f['ids'],ids) and tuple(f['names'])==stage.names and
                    np.allclose(result[:,ARMS.index('field')],f['scores'][:,0]),'Changed field control')
        with (out/f'pred-{n}.npz').open('xb') as f:
            np.savez(f,scores=result,ids=ids,names=stage.names,support_ids=stage.ids,sid=row['sid'],
                     pred=p,anchor=a,arms=ARMS,per_name=history[:,:,0],components=inc)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,packets=len(ids),
          stages=[r for _,r in snapshots],upstream=panel(c),base=c['block_run']))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
