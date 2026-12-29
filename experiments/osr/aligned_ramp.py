"""Fit a short complex envelope through the packet's estimated linear response."""
import os
import sys
from time import perf_counter
import numpy as np

from experiments.pamf_phase2_practical.io import read,write,require
from . import aligned_influence as prev
from .aligned_influence import SHAPE,base,parent,quality,cond
from .tangent import ideal

SPACE=prev.SPACE+"-ramp-v1"
LAGS=np.arange(-5,6)
SHORT=np.arange(60,140)
LONG=np.arange(206,251)
TRAIN=np.r_[SHORT,LONG]
TIMES=np.arange(45)[:,None]-LAGS
X=np.vstack((ideal(SHORT[:,None]-LAGS,False),ideal(LONG[:,None]-LAGS,True)))
STEADY=ideal(TIMES,False)
ONSET=STEADY*(TIMES>=0)
BASIS=ONSET[:,:,None]*(TIMES[:,:,None]//2==np.arange(20))
OBS=(2,5,20)
WIDTH=156+100
MODES=("ramp","raw_ramp","restored_ramp","first","second","inphase","quadrature",
       "shape","amplitude","matched","direct","steady","filter")
CONTROLS=("plane_margin","locked_plane","tangent","conditional","tangent_link","clipped",
          "locked_tangent","locked_tangent_union","locked_flat","locked_clipped","locked_nonleading",
          "locked_all_views","locked_drop_tangent")+quality.CHECKS
ARMS=CONTROLS+MODES+tuple(k+"_link" for k in MODES)+tuple("locked_"+k for k in MODES)
PRIMARY="locked_ramp"


def infer(iq):
    require(iq.ndim==3 and iq.shape[1:]==(2,256) and np.isfinite(iq).all(),"Expected one received field")
    x=iq[:,0].astype(float)+1j*iq[:,1]
    r=x[:,SHORT].reshape(-1,4,20)
    scale=np.sqrt(np.mean(abs(r)**2,axis=(1,2)))
    require((scale>1.e-9).all(),"Missing short field")
    omega=np.angle((r[:,1:]*r[:,:-1].conj()).sum((1,2)))/20.
    y=x*np.exp(-1j*omega[:,None]*np.arange(256))/scale[:,None]
    short=y[:,SHORT].reshape(-1,4,20)
    noise=(abs(short-short.mean(1,keepdims=True))**2).sum((1,2))/60.
    ridge=(noise+1.e-6)*len(LAGS)
    gram=X.conj().T@X
    h=np.linalg.solve(gram+ridge[:,None,None]*np.eye(len(LAGS)),
                      (y[:,TRAIN]@X.conj())[:,:,None])[:,:,0]
    return y,h,noise


def observe(iq,*,sufficient=False):
    y,h,noise=infer(iq)
    # 20 consecutive two-sample complex envelope coefficients; coefficient changes
    # at the antenna side pass through exactly the same fitted FIR as the preamble.
    design=np.einsum("bl,tlk->btk",h,BASIS,optimize=True)
    adj=design.conj().transpose(0,2,1)
    gram=adj@design
    energy=gram.diagonal(axis1=1,axis2=2).real
    lam=noise+.05*energy.mean(1)+1.e-8
    system=gram+lam[:,None,None]*np.eye(20)
    edge=y[:,:45]-h@ONSET.T
    quiet=y[:,140:185]-h@STEADY.T
    rhs=adj@np.stack((edge,quiet),axis=-1)
    fitted=np.linalg.solve(system,rhs)
    matched=rhs[:,:,0]/(energy+lam[:,None])
    ref=(h@ONSET.T)[:,:40].reshape(-1,20,2)
    direct=(ref.conj()*edge[:,:40].reshape(-1,20,2)).sum(2)/((abs(ref)**2).sum(2)+lam[:,None])
    # The FIR by itself is a nuisance control; fix its common complex phase.
    phase=np.angle(h[np.arange(len(h)),abs(h).argmax(1)])
    filt=np.pad(h*np.exp(-1j*phase[:,None]),((0,0),(0,9)))
    data=[fitted[:,:,0],fitted[:,:,1],matched,direct,filt]
    if sufficient:
        energy=np.column_stack((noise,(abs(edge)**2).sum(1),(abs(quiet)**2).sum(1)))
        data.append(np.pad(energy,((0,0),(0,17))))
    return np.stack(data,axis=1).astype(np.complex64)


def paired(raw,restored):
    core=base.paired(raw,restored).reshape(len(raw),2,156)
    obs=np.stack((observe(raw),observe(restored)),axis=1)
    return np.concatenate((core,obs.reshape(len(raw),2,-1)),axis=2)


def split(data):
    require(data.shape[1:]==(2,WIDTH) and np.isfinite(data).all(),"Wrong onset descriptor")
    return data[:,:,:156].reshape(len(data),*SHAPE),data[:,:,156:].reshape(len(data),*OBS)


def views(x):
    a,b,c,d,h=np.moveaxis(x.astype(np.complex128),2,0)
    return (a,a[:,:1],a[:,1:],a[:,:,:10],a[:,:,10:],a.real,a.imag,
            a-a.mean(2,keepdims=True),abs(1.+a),c,d,b,h)


def distances(support,q):
    n,k=support.shape[:2]
    result=[]
    for v,x in zip(views(support.reshape(n*k,*OBS)),views(q),strict=True):
        mu=v.reshape(n,k,*v.shape[1:]).mean(1)
        variance=(abs(v-v.mean(0))**2).mean((0,2))
        d=(abs(x[:,None]-mu)**2).mean(-1)
        d=(d/(variance+1.e-10)).mean(-1)
        other=(d.sum(1,keepdims=True)-d)/(n-1)
        result.append(np.log(np.maximum(other,0.)+1.e-8)-np.log(d+1.e-8))
    return np.stack(result,axis=2)


def calibrate(x,*,score=distances):
    n=len(x)
    a=np.concatenate([score(np.delete(x,f,axis=1),x[:,f]) for f in range(5)])
    i,j=np.arange(5*n),np.tile(np.arange(n),5)
    true=a[i,j].copy()
    a[i,j]=-np.inf
    rival=a.max(1)
    cut=.5*(true.mean(0)+rival.mean(0))
    scale=np.sqrt(.5*(true.var(0)+rival.var(0))+1.e-10)
    return np.stack((cut,scale)),dict(top=((true>rival)+.5*(true==rival)).mean(0).tolist(),
                   support_gap=((true-rival).mean(0)/scale).tolist())


def combine(history,controls,extra,*,modes=MODES,arms=ARMS):
    require(controls.shape==(*extra.shape[:2],len(CONTROLS)) and extra.shape[2]==len(modes)
            and np.isfinite(controls).all() and np.isfinite(extra).all(),"Invalid onset table")
    link=controls[:,:,CONTROLS.index("tangent_link"),None]+np.tanh(.5*extra)
    backup=np.tanh(.5*controls[:,:,CONTROLS.index("clipped"),None])
    local=np.maximum(link,backup)
    locked=local.copy()
    if history is not None:
        n=history.shape[1]
        require(history.shape==(len(local),n,len(arms)) and n<local.shape[1],"Wrong prefix")
        locked[:,:n]=np.minimum(history[:,:,-len(modes):],locked[:,:n])
    return np.concatenate((controls,extra,local,locked),axis=2)


class Bank(prev.Bank):
    verifier="aligned_ramp"
    space=SPACE
    arms=ARMS
    modes=MODES
    primary=PRIMARY
    obs=OBS
    unpack=staticmethod(split)
    score=staticmethod(distances)
    calibration=staticmethod(calibrate)
    combine=staticmethod(combine)

    def __init__(self):
        super().__init__()
        self.ramps=np.empty((0,5,*self.obs),dtype=np.complex64)
        self.cuts=[]

    def register(self,bank,added,ids,*,frozen=None):
        fields,extra=self.unpack(added)
        require(tuple(ids)==bank.ids[len(self.ids):] and len(added)==len(ids),"Wrong support order")
        if frozen is None:
            super().register(bank,fields,ids)
        else:
            require(bank.ids==frozen.ids and bank.names==frozen.names,"Stale reference bank")
            self._append(bank,frozen.fields,frozen.stages[-1][1].rule)
        self.ramps=np.concatenate((self.ramps,extra.astype(np.complex64).reshape(-1,5,*self.obs)))
        cut,stats=self.calibration(self.ramps)
        self.cuts.append(cut)
        return stats

    def save(self,path):
        require(self.stages and len(self.stages)==len(self.cuts),"Missing calibration")
        with path.open("xb") as f:
            np.savez(f,space=self.space,names=self.names,ids=self.ids,support=self.fields,ramps=self.ramps,
                     cuts=np.stack(self.cuts),sizes=[len(b.names) for b,_ in self.stages],
                     **{f"rule_{len(b.names)}":m.rule for b,m in self.stages})

    @classmethod
    def load(cls,path,bank_file):
        seq=super().load(path,bank_file)
        with np.load(path,allow_pickle=False) as f:
            x,a=f["ramps"],f["cuts"]
            require(x.shape==(len(seq.names),5,*cls.obs) and a.shape==(len(seq.stages),2,len(cls.modes))
                    and np.isfinite(x).all() and np.isfinite(a).all() and (a[:,1]>0).all(),"Wrong ramp state")
            seq.ramps=x
            seq.cuts=list(a)
        return seq

    def claim_value(self,n,edge,j,k):
        return self.score(self.ramps[:n],edge)[0,j,k]

    def verify_claim(self,feature,fields,name,*,space,arm=None):
        arm=self.primary if arm is None else arm
        require(space==parent.SPACE and feature.shape==(parent.DEPTH,320) and arm.startswith("locked_")
                and arm[7:] in self.modes,"Expected one current feature and ramp decision")
        j=self.names.index(name)
        short,edge=self.unpack(fields[None])
        y=cond.witness(short)
        values=[]
        for (bank,model),cut in zip(self.stages,self.cuts,strict=True):
            n=len(bank.names)
            if j>=n:
                continue
            s,_,_,z=bank.gate.full(feature[None])
            plane=bank.table(s,z)[0,j,2]
            cross=bank.gate.kernel(feature[None],bank.gate.bank)[0].mean(0)
            signal=model.fit.score(cross,y)
            t=(signal[0,j,1]-model.cut[1])/model.scale[1]
            rescue=prev.scores(signal,z[:,:6],model.extra)[0,j,prev.DELETIONS.index("clipped")]
            k=self.modes.index(arm[7:])
            v=(self.claim_value(n,edge,j,k)-cut[0,k])/cut[1,k]
            score=plane+np.tanh(.5*t)+np.tanh(.5*v)
            values.append(float(np.maximum(score,np.tanh(.5*rescue))))
        require(np.isfinite(values).all(),"Invalid dynamic score")
        value=min(values)
        return dict(candidate=name,margin=value,accepted=value>=0,output=name if value>=0 else None)


def run_frozen(c,root,cap,evidence,dst,extract,probe,*,bank_type=Bank):
    import torch
    from .predict import take
    src=root.parent/c["ramp_ref"]/"osr"
    meta=read(src/"complete.json")
    require(meta["module"]==prev.SPACE and not meta["truth_read"] and not meta["query_fit"]
            and meta["model_seed"]==c["seed"] and meta["parent"]==c["parent"]
            and meta["field_ref"]==c["field_ref"] and meta["support_and_blind_inputs"]==c["evidence_ref"]
            and [a["split"] for a in meta["records"]]==c["splits"],"Unmatched R156 source")
    records=[]
    seq=bank_type()
    for n,sid,row in zip(c["stages"],c["splits"],meta["records"],strict=True):
        f=evidence/f"state-{n}.npz"
        old=prev.Bank.load(src/f.name,f)
        with np.load(cap/(sid+".npz"),allow_pickle=False) as data:
            added,tx,iq=take(data,c,sid,len(seq.names),n,seq.ids)
        require(row["reused"]==c["member_ref"] and seq.names+tuple(tx)==old.names
                and len(old.names)==n and seq.ids+tuple(added)==old.ids,"Mismatched registration")
        start=perf_counter()
        samples=extract(iq)
        mid=perf_counter()
        stats=seq.register(old.stages[-1][0],samples,added,frozen=old)
        elapsed=perf_counter()-mid
        file=dst/f.name
        seq.save(file)
        seq=bank_type.load(file,f)
        times=[]
        for _ in range(6):
            tic=perf_counter()
            feature,fields=extract(probe,True)
            seq.verify_claim(feature[0],fields[0],seq.names[0],space=parent.SPACE)
            torch.cuda.synchronize()
            times.append((perf_counter()-tic)*1000.)
        records.append(dict(classes=n,split=sid,added=len(added),support_feature_s=mid-start,fit_s=elapsed,
                   state_bytes=f.stat().st_size+file.stat().st_size,incremental_state_bytes=file.stat().st_size,
                   b1_median_ms=float(np.median(times[1:])),b1_p95_ms=float(np.quantile(times[1:],.95)),
                   quality_scale=row["quality_scale"],**stats))
        print("RAMP_FROZEN",n,elapsed,flush=True)
    with np.load(cap/"query.npz",allow_pickle=False) as data:
        require(set(data.files)=={"ids","iq"},"Wrong observation roles")
        ids,iq=data["ids"],data["iq"]
        require(len(set(ids))==len(ids)==1728 and not set(ids).intersection(seq.ids)
                and iq.shape==(1728,2,256),"Wrong aligned observations")
        start=perf_counter()
        fields=extract(iq)
        _,q=seq.unpack(fields)
        cost=perf_counter()-start
    history=None
    for row,rule in zip(records,seq.cuts,strict=True):
        n=row["classes"]
        start=perf_counter()
        file=f"choices-{n}.npz"
        with np.load(src/file,allow_pickle=False) as a:
            require(str(a["space"])==prev.SPACE and str(a["split"])==row["split"]
                    and tuple(a["names"])==seq.names[:n] and np.array_equal(a["ids"],ids)
                    and not {"truth","y"}.intersection(a.files) and tuple(a["arms"])==prev.ARMS,
                    "Wrong R156 blind table")
            controls=a["scores"][:,:,[prev.ARMS.index(k) for k in CONTROLS]]
        values=np.concatenate([seq.score(seq.ramps[:n],q[i:i+64]) for i in range(0,len(q),64)])
        z=(values-rule[0])/rule[1]
        history=seq.combine(history,controls,z)
        with (dst/file).open("xb") as f:
            np.savez(f,ids=ids,names=seq.names[:n],split=row["split"],arms=seq.arms,space=seq.space,scores=history)
        row.update(query_count=len(ids),decision_s=perf_counter()-start)
        print("RAMP_CHOICES",n,len(ids),flush=True)
    write(dst/"complete.json",dict(module=seq.space,path="osr",records=records,truth_read=False,query_fit=False,
          model_seed=c["seed"],parent=c["parent"],support_and_blind_inputs=c["evidence_ref"],
          field_ref=c["field_ref"],ramp_ref=c["ramp_ref"],modes=seq.modes,query_features_s=cost,
          gpu=os.environ["CUDA_VISIBLE_DEVICES"],peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank,frozen=run_frozen,descriptor=paired)
