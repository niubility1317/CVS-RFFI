"""Three-field projectors from one aligned WiSig packet; no source or query adaptation."""
import os
import sys
from time import perf_counter

import numpy as np

from experiments.pamf_phase2_practical.io import read, write, require
from . import aligned_plane as parent
from .aligned_predict import check_config
from .preamble import align
from .sequence_snapshot import prefixes

SPACE = parent.SPACE + "-field-projector-v1"
BINS = np.r_[-26:0,1:27]
ACTIVE = BINS % 4 == 0
SHAPE = (2,52,3)
MODES = ("raw","dura","short","late","power","displaced","active","quiet","flat","joint")
LINKS = ("power","late","joint")
ARMS = (("plane_margin","locked_plane") + MODES + tuple(a+"_link" for a in LINKS)
        + tuple("locked_"+a for a in LINKS))
PRIMARY = "locked_joint"


def tones(iq):
    """Three complete 3.2 us blocks at 25 Msps. The third straddles the transition."""
    require(iq.ndim==3 and iq.shape[1:]==(2,256),"Expected one aligned window per row")
    z,_=align(iq)
    fields=z[:,:240].reshape(-1,3,80)
    return (np.fft.fft(fields,axis=2)[:,:,BINS].transpose(0,2,1)/80).astype(np.complex64)


def paired(raw,restored):
    require(raw.shape==restored.shape,"Expected matched observations")
    return np.stack((tones(raw),tones(restored)),axis=1)


def unit(x):
    norm=np.linalg.norm(x,axis=-1,keepdims=True)
    return np.divide(x,norm,out=np.zeros_like(x),where=norm>0)


def project(x):
    """Real isometric coordinates of zz*/||z||^2; unobserved zero bins contribute zero."""
    z=unit(x.astype(np.complex128))
    i,j=np.triu_indices(z.shape[-1],1)
    v=np.sqrt(2.)*z[...,i]*z[...,j].conj()
    return np.concatenate((abs(z)**2,v.real,v.imag),axis=-1)


def representations(z):
    require(z.shape[1:]==SHAPE and np.isfinite(z).all(),"Invalid field samples")
    full=project(z)
    moved=z.copy()
    moved[...,2]=np.roll(z[...,2],1,axis=-1)
    return (full[:,:1],full[:,1:],project(z[...,:2]),project(z[...,1:]),full[...,:3],
            project(moved),full[:,:,ACTIVE],full[:,:,~ACTIVE],full,full)


def fit(v,n,k,weighted):
    """Support-centred cosine, weighting each path and frequency by repeatability."""
    x=v.reshape(n,k,*v.shape[1:])
    mu=x.mean(1)
    origin=mu.mean(0)
    b=((mu-origin)**2).sum((0,3))/(n-1)
    w=((x-mu[:,None])**2).sum((0,1,4))/(n*(k-1))
    weight=np.divide(b,b+w,out=np.zeros_like(b),where=b+w>0) if weighted else np.ones_like(b)
    gain=np.sqrt(weight)[...,None]
    ref=unit(((mu-origin)*gain).reshape(n,-1))
    return origin,gain,ref


def response(plan,x):
    origin,gain,ref=plan
    return unit(((x-origin)*gain).reshape(len(x),-1))@ref.T


def calibrate(z, *, modes=MODES, describe=representations):
    require(z.ndim==5 and z.shape[1:]==(5,*SHAPE) and len(z)>=2,"Need complete five-shot groups")
    n=len(z)
    ix=np.arange(n*5).reshape(n,5)
    descriptors=describe(z.reshape(-1,*SHAPE))
    folds=[]
    for f in range(5):
        keep=np.delete(ix,f,axis=1).ravel()
        folds.append(np.stack([response(fit(v[keep],n,4,key!="flat"),v[ix[:,f]])
                               for key,v in zip(modes,descriptors,strict=True)],axis=2))
    data=np.concatenate(folds)
    i,y=np.arange(n*5),np.tile(np.arange(n),5)
    correct=data[i,y].copy()
    data[i,y]=-np.inf
    other=data.max(1)
    cut=.5*(correct.mean(0)+other.mean(0))
    scale=np.sqrt(.5*(correct.var(0)+other.var(0))+1.e-10)
    _,gain,_=fit(descriptors[modes.index("joint")],n,5,True)
    info=dict(support_top=((correct>other)+.5*(correct==other)).mean(0).tolist(),
              active_weight=(gain[:,ACTIVE]**2).mean((1,2)).tolist(),
              quiet_weight=(gain[:,~ACTIVE]**2).mean((1,2)).tolist())
    return np.stack((cut,scale)),info


class Model:
    modes=MODES
    describe=staticmethod(representations)

    def __init__(self,support,rule):
        require(rule.shape==(2,len(self.modes)) and np.isfinite(rule).all() and np.all(rule[1]>0),
                "Missing support calibration")
        self.rule=rule
        vs=self.describe(support.reshape(-1,*SHAPE))
        self.plans=[fit(v,len(support),5,key!="flat") for key,v in zip(self.modes,vs,strict=True)]

    def margins(self,q):
        scores=np.stack([response(p,v) for p,v in zip(self.plans,self.describe(q),strict=True)],axis=2)
        return (scores-self.rule[0])/self.rule[1]

    def joint(self,q):
        """Only the deployed joint field is evaluated for a live probe."""
        j=self.modes.index("joint")
        score=response(self.plans[j],project(q))
        return (score-self.rule[0,j])/self.rule[1,j]

    deployed=joint


def update(previous,plane,z,*,modes=MODES,linked=LINKS,arms=ARMS):
    require(z.shape==(*plane.shape,len(modes)) and np.isfinite(z).all()
            and np.isfinite(plane).all(),"Bad evidence")
    links=plane[:,:,None]+np.tanh(.5*z[:,:,[modes.index(a) for a in linked]])
    locked=np.concatenate((plane[:,:,None],links),axis=2)
    if previous is not None:
        n=previous.shape[1]
        require(previous.shape==(len(z),n,len(arms)) and n<plane.shape[1],"Bad prefix")
        old=previous[:,:,[arms.index("locked_"+a) for a in ("plane",*linked)]]
        locked[:,:n]=np.minimum(locked[:,:n],old)
    return np.concatenate((plane[:,:,None],locked[:,:,:1],z,links,locked[:,:,1:]),axis=2)


class Bank:
    """All historical registration stages share the same immutable support array."""
    verifier="aligned_projective"
    space=SPACE
    arms=ARMS
    model_type=Model
    combine=staticmethod(update)
    needs_features=False

    def fit_rule(self,bank,fields):
        return calibrate(fields,modes=self.model_type.modes,describe=self.model_type.describe)

    def make_model(self,bank,fields,rule):
        return self.model_type(fields,rule)

    def claim_correction(self,model,feature,fields,j):
        return model.deployed(fields[None])[0,j]

    def __init__(self):
        self.stages=[]
        self.names=self.ids=()
        self.fields=np.empty((0,5,*SHAPE),dtype=np.complex64)

    def _append(self,bank,fields,rule):
        k=len(self.names)
        require(bank.space==parent.SPACE and bank.version==parent.VERSION
                and bank.names[:k]==self.names and bank.ids[:5*k]==self.ids
                and list(bank.gate.counts)==[len(b.names) for b,_ in self.stages]+[len(bank.names)]
                and len(bank.names)>k and fields.shape==(len(bank.names),5,*SHAPE)
                and np.isfinite(fields).all(),"Mismatched enrollment")
        self.stages.append((bank,self.make_model(bank,fields,rule)))
        self.names,self.ids,self.fields=bank.names,bank.ids,fields

    def register(self,bank,added,ids):
        require(tuple(ids)==bank.ids[len(self.ids):] and added.shape==(len(ids),*SHAPE),
                "Wrong support order or incomplete update")
        fields=np.concatenate((self.fields,added.astype(np.complex64).reshape(-1,5,*SHAPE)))
        rule,info=self.fit_rule(bank,fields)
        self._append(bank,fields,rule)
        return info

    def save(self,path):
        require(self.stages,"Missing registration")
        with path.open("xb") as f:
            np.savez(f,space=self.space,names=self.names,ids=self.ids,support=self.fields,
                     sizes=[len(b.names) for b,_ in self.stages],rules=np.stack([m.rule for _,m in self.stages]))

    @classmethod
    def load(cls,path,bank_file):
        bank=parent.Membership.load(bank_file)
        seq=cls()
        with np.load(path,allow_pickle=False) as f:
            fields=f["support"]
            require(str(f["space"])==cls.space and tuple(f["names"])==bank.names and
                    tuple(f["ids"])==bank.ids and np.array_equal(f["sizes"],bank.gate.counts)
                    and fields.shape==(len(bank.names),5,*SHAPE),"Wrong registered fields")
            for stage,w in zip(prefixes(bank),f["rules"],strict=True):
                seq._append(stage,fields[:len(stage.names)],w)
        return seq

    def verify_claim(self,feature,fields,name,*,space):
        require(space==parent.SPACE and feature.shape==(parent.DEPTH,320)
                and fields.shape==SHAPE and np.isfinite(fields).all(),"Expected one aligned descriptor")
        j=self.names.index(name)
        result=[]
        for bank,model in self.stages:
            if j>=len(bank.names):
                continue
            s,_,_,z=bank.gate.full(feature[None])
            plane=bank.table(s,z)[0,j,2]
            result.append(float(plane+np.tanh(.5*self.claim_correction(model,feature,fields,j))))
        require(np.isfinite(result).all(),"Nonfinite decision")
        score=min(result)
        return dict(candidate=name,margin=score,accepted=score>=0,output=name if score>=0 else None)


def run(path, config, *, bank_type=Bank, frozen=None, descriptor=paired):
    import torch
    from experiments.pamf_phase2_practical.scalr_pilot import runtime, _freeze
    from experiments.pamf_phase2_practical.r42_suite_worker import _restore, head_columns
    from experiments.pamf_phase2_practical.features import load_G
    from .predict import check, take
    c,rt,root=runtime(config)
    check_config(c)
    require(path=="osr" and c["verifier"]==bank_type.verifier,"Wrong verifier")
    cap=root.parent/c["aligned_run"]/"open_capsule"
    check(read(cap/"manifest.json"),c)
    base=root.parent/c["evidence_ref"]/path
    source=read(base/"complete.json")
    require(source["module"]==parent.SPACE and not source["truth_read"] and not source["query_fit"]
            and source["parent"]==c["parent"] and source["model_seed"]==c["seed"]
            and [r["split"] for r in source["records"]]==c["splits"], "Wrong R127 source")
    dst=root/path
    dst.mkdir()
    reader,bridge,_=_freeze(c,rt)
    engine=load_G(rt,"cuda:0")
    columns=head_columns(read(rt["source_contract"])["classes"],rt["old_classes"])

    def encode(x,restored):
        f,extra=parent.encode(reader,x,"cuda:0",c["batch"])
        return bridge.transform(f,restored=restored,old_columns=columns),f,extra

    def extract(a,live=False):
        restored=_restore(engine,a,"cuda:0",c["batch"],True)
        z=descriptor(a,restored)
        return (parent.extract(a,restored,encode),z) if live else z

    probe=np.random.default_rng(90).normal(size=(1,2,256)).astype("f")
    feature,fields=extract(probe,True)
    require(np.isfinite(feature).all() and np.isfinite(fields).all(),"Invalid frozen frontend")
    print("PROJECTIVE_SMOKE_PASS",flush=True)
    if frozen is not None:
        return frozen(c,root,cap,base,dst,extract,probe)
    seq,records=bank_type(),[]
    for n,sid in zip(c["stages"],c["splits"],strict=True):
        f=base/f"state-{n}.npz"
        bank=parent.Membership.load(f)
        with np.load(cap/(sid+".npz"),allow_pickle=False) as data:
            added,tx,iq=take(data,c,sid,len(seq.names),n,seq.ids)
        require(len(bank.names)==n and seq.names+tuple(tx)==bank.names,"Wrong support bank")
        tic=perf_counter()
        fields=extract(iq)
        mid=perf_counter()
        info=seq.register(bank,fields,added)
        duration=perf_counter()-mid
        file=dst/f.name
        seq.save(file)
        seq=bank_type.load(file,f)
        times=[]
        for _ in range(6):
            start=perf_counter()
            feature,fields=extract(probe,True)
            seq.verify_claim(feature[0],fields[0],seq.names[0],space=parent.SPACE)
            torch.cuda.synchronize()
            times.append((perf_counter()-start)*1000.)
        records.append(dict(classes=n,split=sid,added=len(added),
                support_feature_s=mid-tic,fit_s=duration,state_bytes=f.stat().st_size+file.stat().st_size,
                incremental_state_bytes=file.stat().st_size,b1_median_ms=float(np.median(times[1:])),
                b1_p95_ms=float(np.quantile(times[1:],.95)),**info))
        print("PROJECTIVE_FROZEN",n,duration,flush=True)

    with np.load(cap/"query.npz",allow_pickle=False) as f:
        require(set(f.files)=={"ids","iq"} and f["iq"].shape==(1728,2,256),"Invalid observations")
        ids=f["ids"]
        require(len(ids)==len(set(ids))==1728 and not set(ids).intersection(seq.ids),
                "Invalid query IDs")
        tic=perf_counter()
        inputs=extract(f["iq"],True) if bank_type.needs_features else (extract(f["iq"]),)
        require(all(len(v)==len(ids) for v in inputs),"Mismatched query features")
        query_s=perf_counter()-tic
    print("FIELD_EXTRACTION",len(ids),query_s,flush=True)
    table=None
    for row in records:
        n=row["classes"]
        tic=perf_counter()
        snapshot=bank_type.load(dst/f"state-{n}.npz",base/f"state-{n}.npz")
        bank,model=snapshot.stages[-1]
        with np.load(base/f"choices-{n}.npz",allow_pickle=False) as f:
            require(str(f["space"])==parent.SPACE and str(f["split"])==row["split"]
                    and tuple(f["names"])==bank.names and np.array_equal(f["ids"],ids)
                    and not {"truth","y"}.intersection(f.files),"Unmatched R127 blind table")
            plane=f["claims"][:,:,2]
        scores=np.concatenate([model.margins(*(v[i:i+128] for v in inputs))
                               for i in range(0,len(ids),128)])
        table=bank_type.combine(table,plane,scores)
        require(np.allclose(scores[:1],model.margins(*(v[:1] for v in inputs)),rtol=1.e-6,atol=1.e-6),
                "Cross-query dependence")
        with (dst/f"choices-{n}.npz").open("xb") as f:
            np.savez(f,ids=ids,names=bank.names,split=row["split"],arms=bank_type.arms,space=bank_type.space,scores=table)
        row.update(query_count=len(ids),decision_s=perf_counter()-tic)
        print("PROJECTIVE_CHOICES",n,len(ids),flush=True)
    write(dst/"complete.json",dict(module=bank_type.space,path=path,records=records,truth_read=False,
          query_fit=False,model_seed=c["seed"],parent=c["parent"],support_and_blind_inputs=c["evidence_ref"],
          modes=bank_type.model_type.modes,query_features_s=query_s,gpu=os.environ["CUDA_VISIBLE_DEVICES"],
          peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=="__main__":
    run(*sys.argv[1:])
