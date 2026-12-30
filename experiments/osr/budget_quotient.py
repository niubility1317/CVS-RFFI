"""A probe-local two-field transfer quotient and conditional alignment with held-out block predictions."""
from time import perf_counter
import sys

import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import read,write,require
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from .budget_interface import check,support,POSITION,panel,published,original
from . import budget_temporal as previous,budget_replay as replay,budget_oob as oob
from .budget_propensity import SOURCE
from .budget_density import train,apply
from .budget_episode import omit
from .preamble import align
from .tangent import ideal

PRIMARY='field_alignment'
ARMS=(PRIMARY,'projective','shape','ratio_only','residual_cfo','direct_cfo','without_history',
      'all_correction','baseline','named','static','anchor_lr')
VERSION='short-long-projective-v1'
TONES=np.r_[-6:0,1:7]
T=np.arange(206,251)
LAGS=np.arange(-5,6)
LONG=ideal(T[:,None]-LAGS,True)
STEADY=np.fft.fft(ideal(np.arange(20),False))[TONES]/20.
FOURIER=np.exp(-2j*np.pi*TONES[:,None]*LAGS/20.)
OBS=np.r_[np.arange(20,180),T]
X=np.vstack((ideal(np.arange(20,180)[:,None]-LAGS,False),LONG))
GRID=(OBS-OBS.mean())/20.


def solve(H,z,noise):
    m=H.conj().T@H
    regular=m+len(LAGS)*(noise[:,None,None]+1.e-6)*np.eye(len(LAGS))
    return np.linalg.solve(regular,(z@H.conj())[:,:,None])[:,:,0]


def project(a,b):
    total=np.abs(a)**2+np.abs(b)**2
    u=a*np.conj(b)
    return np.stack((np.abs(a)**2-np.abs(b)**2,2*u.real,2*u.imag),axis=-1)/total.clip(1.e-12)[:,:,None]


def measure(iq):
    require(iq.shape[1:]==(2,256) and np.isfinite(iq).all(),'One received WiSig packet required')
    initial,angle=align(iq)
    cycles=initial[:,20:180].reshape(-1,8,20)
    noise=(abs(cycles-cycles.mean(1,keepdims=True))**2).sum((1,2))/140.
    # Fit a single complex impulse response. Profile it out of the carrier derivative.
    correction=np.zeros(len(iq))
    for _ in range(2):
        obs=initial[:,OBS]*np.exp(-1j*correction[:,None]*GRID)
        model=solve(X,obs,noise)@X.T
        slope=1j*GRID*model
        direction=slope-solve(X,slope,noise)@X.T
        energy=np.sum(abs(direction)**2,axis=1).clip(1.e-9)
        step=(direction.conj()*(obs-model)).sum(1).real/energy
        correction+=np.clip(step,-np.pi/8,np.pi/8)
    x=initial*np.exp(-1j*correction[:,None]*np.arange(256)/20.)
    short=np.fft.fft(x[:,20:180].reshape(-1,8,20).mean(1),axis=1)[:,TONES]/(20.*STEADY)
    taps=solve(LONG,x[:,T],noise)
    long=taps@FOURIER.T
    common=(short*long.conj()).sum(1)
    offset=np.exp(-1j*np.angle(common))
    u=project(short,long)
    w=project(short*offset[:,None],long)
    # The effective response may vanish within a narrow notch.
    power=(abs(short)**2+abs(long)**2)
    precision=power/(power+noise[:,None]+1.e-9)
    freq=np.column_stack((angle+correction,angle,noise/energy,noise))
    return u,w,precision,freq


def similarity(q,ref):
    u,w,precision,f=q
    v,z,reliability,r=ref
    weight=precision[:,None]*reliability[None]
    def match(a,b):
        inner=np.einsum('itd,jtd->ijt',a,b,optimize=True)
        return (inner*weight).sum(2)/weight.sum(2).clip(1.e-8)
    def freq(j):
        gap=abs(f[:,None,j]-r[None,:,j])
        err=(f[:,None,2]+r[None,:,2]+1.e-10)**.5
        return -np.log1p(gap/err)
    return np.stack((match(u,v),match(w,z),match(w[:,:,:1],z[:,:,:1]),
                     match(w[:,:,1:],z[:,:,1:]),freq(0),freq(1)),axis=2)


def features(t,g):
    # No statistic here pools probe rows. Each score may only depend on the current roster.
    n=t.shape[1]
    def norm(z):
        return (z-z.mean(1,keepdims=True))/np.sqrt(z.var(1,keepdims=True)+1.e-8)
    a=norm(t)
    b=norm(g)
    winner=a.argmax(1)
    expand=a[:,:,None]
    agree=logsumexp(expand+b,axis=1)-logsumexp(a,axis=1)[:,None]-logsumexp(b,axis=1)+np.log(n)
    physical=np.stack((agree,b[np.arange(len(t)),winner],b.max(1),
                       (expand*b).mean(1),g.max(1)),axis=2)
    common=np.column_stack((t.max(1),t.mean(1),t.std(1),a.max(1)))
    def augment(indices):
        return np.column_stack((common,physical[:,indices,:].reshape(len(g),-1)))
    return (common,augment([0,1,2,3,4]),augment([0]),augment([1,2,3]),
            augment([0,1,2,3]),augment([4]),augment([5]))


def episode_features(v,table):
    # The same omitted support block is removed from both the physical and earlier verifier evidence.
    return features(table.mean(2)-table.std(2,ddof=1)/np.sqrt(3.),v.mean(2))


def learn(data,o):
    n=o.shape[1]
    g=similarity(data,data)
    x=[]
    mask=[]
    for b in range(4):
        probe=np.arange(n*20)%20//5==b
        y=np.flatnonzero(probe)//20
        f=g[probe][:,~probe].reshape(-1,n,15,6)
        scores=o[probe].sum(3)
        for good,idx in ((True,(y+1+np.arange(len(y))%(n-1))%n),(False,y)):
            x.append(episode_features(omit(f,idx),omit(scores,idx)))
            mask.append(np.full(len(y),good))
    return tuple(train(np.concatenate(parts),np.concatenate(mask)) for parts in zip(*x,strict=True))


def estimated(signal,template,table,params):
    g=similarity(signal,template).reshape(len(table),table.shape[1],20,6)
    terms=[]
    for b in range(4):
        keep=np.arange(20)//5!=b
        z=episode_features(g[:,:,keep],np.delete(table.sum(3),b,axis=2))
        logits=np.column_stack([apply(v,w) for v,w in zip(z,params,strict=True)])
        terms.append(logits)
    scores=np.mean(terms,axis=0)
    return scores[:,1:]-scores[:,0,None]

def register(root,c,cal,out,stages):
    inputs=[]
    models=[]
    old=0
    for (n,sid,tx,ids,y,x),(state,row) in zip(support(root.parent,c),stages,strict=True):
        inputs.append(x)
        tick=perf_counter()
        template=measure(np.concatenate(inputs))
        o,_=oob.merge(cal,n,sid,state.ids,old)
        params=learn(template,o)
        path=out/f'fields-{n}.npz'
        with path.open('xb') as f:
            np.savez(f,version=VERSION,sid=sid,ids=state.ids,names=state.names,
                     **{f'x{i}':v for i,v in enumerate(template)},**{f'w{i}':v for i,v in enumerate(params)})
        with np.load(path,allow_pickle=False) as f:
            require(str(f['version'])==VERSION and str(f['sid'])==sid and
                    tuple(f['names'])==state.names and tuple(f['ids'])==state.ids,'Stale field model')
            models.append((tuple(f[f'x{i}'] for i in range(4)),tuple(f[f'w{i}'] for i in range(7))))
        row.update(fit_s=perf_counter()-tick,detector_bytes=row['detector_bytes']+path.stat().st_size)
        old=n
    return models


def run(path,config):
    c,rt,root=runtime(config)
    check(c)
    if path=='score':
        from .budget_score import score
        score(root,c,ARMS,PRIMARY)
        return
    require(path=='osr' and c['verifier']=='budget_quotient' and c['calibration_run']==SOURCE[panel(c)],
            'Wrong support estimator')
    d,paths=previous.frozen(root,c)
    calibration=root.parent/c['calibration_run']/'osr'
    meta=read(calibration/'complete.json')
    require(meta['run']==c['calibration_run'] and meta['base']==c['block_run'] and
            meta['upstream']==panel(c) and meta['space']==POSITION,'Mismatched registration')
    replay.device(c,rt,published(rt['project'],c,'scalr_pooled_run'))
    out=root/path
    out.mkdir()
    snapshots=previous.enroll(root,c,out,paths)
    models=register(root,c,calibration,out,snapshots)
    print('FIELD_CALIBRATION_FROZEN',flush=True)
    cap,_=original(root.parent)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        require(set(f)=={'iq','ids'},'Unexpected packet fields')
        keys,x=f['ids'],f['iq']
    t=perf_counter()
    query=measure(x)
    packet_s=perf_counter()-t
    baseline=None
    historical=None
    for info,(template,params) in zip(previous.inputs(root,c,snapshots,d,paths),models,strict=True):
        stage,row,ids,table,p,a,base,ep=info
        require(np.array_equal(keys,ids),'Changed query coordinates')
        tic=perf_counter()
        single=estimated(measure(x[:1]),template,table[:1],params)
        mid=perf_counter()
        inc=np.concatenate([estimated(tuple(v[j:j+64] for v in query),template,table[j:j+64],params)
                            for j in range(0,len(keys),64)])
        row.update(B1_detector_s=mid-tic,detector_s=perf_counter()-mid)
        require(np.allclose(inc[:1],single,rtol=1.e-6,atol=1.e-6),'Inter-packet dependence')
        old=previous.lower(table.sum(3))+np.tanh(ep[:,None]/2)
        local=old[:,:,None]+np.tanh(inc[:,None,:]/2.)
        current=local[:,:,0].max(1)
        if historical is not None:
            width=historical.shape[1]
            local[:,:width]=np.minimum(local[:,:width],historical)
            old[:,:width]=np.minimum(old[:,:width],baseline)
        historical,baseline=local,old
        claims=local[:,:,0]
        top=claims.max(1)
        result=np.column_stack((local.max(1),current,inc[:,0],old.max(1),
                   claims[np.arange(len(p)),p],base,top))
        require(np.isfinite(result).all() and result.shape==(len(ids),len(ARMS)),'Invalid correction')
        with (out/f"pred-{row['n']}.npz").open('xb') as stream:
            np.savez(stream,scores=result,ids=ids,names=stage.names,support_ids=stage.ids,sid=row['sid'],
                     pred=p,anchor=a,arms=ARMS,per_name=claims)
    write(out/'complete.json',dict(run=c['run_id'],space=POSITION,arms=ARMS,primary=PRIMARY,packets=len(ids),
          stages=[r for _,r in snapshots],upstream=panel(c),base=c['block_run'],packet_s=packet_s))
    print('ALL_PREDICTIONS_FROZEN',flush=True)


if __name__=='__main__':
    run(*sys.argv[1:])
