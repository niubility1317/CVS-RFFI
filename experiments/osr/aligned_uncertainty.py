"""Pairwise nuisance marginalization in matched raw and DURA PAMF coordinates."""
import sys
import os
from time import perf_counter

import numpy as np
from scipy.special import logsumexp

from experiments.pamf_phase2_practical.io import read, require, write
from . import aligned_plane as parent, branch_correlation as branch
from .compact_bank import WIDTHS
from .aligned_predict import check_config

SPACE = parent.SPACE + "-uncertainty-v1"
FIELDS = ("joint","spectrum","time","frequency","pa","sig0","sig1","sig2",
          "time_corr","pa_corr","time_pa_corr")
SINGLE = ("raw","dura","midpoint","projection","mutual","rotated")
ARMS = ("plane_margin","locked_plane",*SINGLE,"mid_link","project_link","mutual_link",
        "rotated_link","locked_mid","locked_mutual","pool_link")
PRIMARY = "locked_mutual"


def blocks(x):
    """Corresponding native coordinates only. Exclude CCA and any added padding."""
    require(x.ndim==3 and x.shape[1:]==(parent.DEPTH,320) and np.isfinite(x).all(),
            "Expected aligned R127 features")
    for j,d in enumerate(WIDTHS):
        yield x[:,[8+j,29+j],:d].astype(float)
    for part in np.split(branch.unfold(x), np.cumsum(branch.BLOCKS)[:-1], axis=-1):
        yield branch.unit(part.astype(float))


def moments(x, k):
    """Intercept of the pair covariance, based only on same-name support residuals."""
    mid=x.mean(1).reshape(len(x)//k,k,-1)
    residual=(mid-mid.mean(1,keepdims=True)).reshape(len(x),-1)
    gram=residual@residual.T
    trace=gram.trace()
    rank=max(1.,trace**2/max(float((gram*gram).sum()),1.e-24))
    tau=max(2.*trace/(len(mid)*(k-1)*rank),1.e-9)
    return tau,rank


def square(x):
    return (x*x).sum(-1)


def distances(a,b):
    return np.maximum(square(a)[:,None]+square(b)-2.*(a@b.T),0.)


def integrate(a,b,u,v,tau,d2):
    """Return quadratic cost and log determinant relative to tau I via a 2x2 solve."""
    aa=tau+square(u)[:,None]
    bb=tau+square(v)[None,:]
    ab=u@v.T
    ua=(u*a).sum(1)[:,None]-u@b.T
    vb=a@v.T-(v*b).sum(1)
    det=np.maximum(aa*bb-ab**2,tau*tau)
    reduction=(bb*ua**2+aa*vb**2-2.*ab*ua*vb)/det
    return np.maximum(d2-reduction,0.)/tau, np.log(det/(tau*tau))


def cost(q,s,tau):
    a,b=q.mean(1),s.mean(1)
    # Uniform motion between the two endpoints has this covariance.
    u,v=(q[:,0]-q[:,1])/np.sqrt(12.),(s[:,0]-s[:,1])/np.sqrt(12.)
    d=distances(a,b)
    proj,volume=integrate(a,b,u,v,tau,d)
    # Same uncertainty lengths and mutual angle, with orientations offset from features.
    shift=a.shape[-1]//2
    rolled,_=integrate(a,b,np.roll(u,shift,axis=1),np.roll(v,shift,axis=1),tau,d)
    return .5*np.stack((distances(q[:,0],s[:,0])/tau,distances(q[:,1],s[:,1])/tau,
                        d/tau,proj,proj+volume,rolled+volume),axis=-1)


def evidence(support, probes, k, params):
    """Geometric mean over fields for the SAME record, then average its density over K."""
    joint=0.
    for s,q,t in zip(support, probes, params, strict=True):
        joint=joint+cost(q,s,t[0])
    per_shot=-joint.reshape(len(joint),-1,k,len(SINGLE))/len(FIELDS)
    return logsumexp(per_shot,axis=2)-np.log(k)


def calibrate(support):
    n=len(support)
    require(n>=2 and support.shape==(n,5,parent.DEPTH,320), "Incomplete enrollment")
    all_blocks=list(blocks(support.reshape(-1,parent.DEPTH,320)))
    index=np.arange(n*5).reshape(n,5)
    pos,neg=[],[]
    for f in range(5):
        keep=np.delete(index,f,axis=1).ravel()
        bank=[b[keep] for b in all_blocks]
        params=[moments(b,4) for b in bank]
        z=evidence(bank,(b[index[:,f]] for b in all_blocks),4,params)
        pos.append(z[np.arange(n),np.arange(n)].copy())
        z[np.arange(n),np.arange(n)]=-np.inf
        neg.append(z.max(1))
    pos,neg=np.concatenate(pos),np.concatenate(neg)
    center=.5*(pos.mean(0)+neg.mean(0))
    scale=np.sqrt(.5*(pos.var(0)+neg.var(0))+1.e-12)
    stats=np.array([moments(b,5) for b in all_blocks])
    report=dict(support_top=[float(v) for v in ((pos>neg)+.5*(pos==neg)).mean(0)],
                residual_rank=stats[:,1].tolist())
    return np.r_[stats.ravel(),center,scale],report


def margins(support, queries, rule):
    require(rule.shape==(2*(len(FIELDS)+len(SINGLE)),) and np.isfinite(rule).all(),
            "Invalid pair calibration")
    params=rule[:2*len(FIELDS)].reshape(-1,2)
    center,scale=rule[2*len(FIELDS):].reshape(2,-1)
    require(np.all(params[:,0]>0) and np.all(scale>0),"Invalid pair scale")
    data=list(blocks(support.reshape(-1,parent.DEPTH,320)))
    return (evidence(data,blocks(queries),5,params)-center)/scale


def combine(previous,plane,z):
    require(z.shape==(*plane.shape,len(SINGLE)) and np.isfinite(z).all()
            and np.isfinite(plane).all(),"Bad nomination-independent evidence")
    links=plane[:,:,None]+np.tanh(.5*z[:,:,2:])
    locks=np.stack((plane,links[:,:,0],links[:,:,2]),axis=2)
    if previous is not None:
        k=previous.shape[1]
        require(previous.shape==(len(plane),k,len(ARMS)) and k<plane.shape[1],"Incorrect prefix")
        old=previous[:,:,[ARMS.index(a) for a in ("locked_plane","locked_mid",PRIMARY)]]
        locks[:,:k]=np.minimum(locks[:,:k],old)
    pool=plane+np.tanh(.5*z[:,:,4].max(1,keepdims=True))
    return np.concatenate((plane[:,:,None],locks[:,:,:1],z,links,locks[:,:,1:],pool[:,:,None]),axis=2)


class Bank:
    """Only enrollment states are retained. No R88 object or query history."""
    def __init__(self):
        self.stages=[]
        self.names=self.ids=()

    def _append(self,bank,w):
        k=len(self.names)
        require(bank.space==parent.SPACE and bank.version==parent.VERSION and
                bank.names[:k]==self.names and bank.ids[:len(self.ids)]==self.ids and len(bank.names)>k
                and list(bank.gate.counts)==[len(b.names) for b,_ in self.stages]+[len(bank.names)]
                and w.shape==(2*(len(FIELDS)+len(SINGLE)),) and np.isfinite(w).all(),
                "Incompatible calibrated enrollment")
        self.names,self.ids=bank.names,bank.ids
        self.stages.append((bank,w))

    def register(self,bank):
        w,info=calibrate(bank.gate.x)
        self._append(bank,w)
        return info

    def save(self,path):
        require(self.stages,"No enrolled devices")
        with path.open("xb") as f:
            np.savez(f,space=SPACE,names=self.names,ids=self.ids,
                     sizes=[len(b.names) for b,_ in self.stages],rules=np.stack([w for _,w in self.stages]))

    @classmethod
    def load(cls,path,bank_file):
        seq=cls()
        current=parent.Membership.load(bank_file)
        with np.load(path,allow_pickle=False) as f:
            require(str(f["space"])==SPACE and tuple(f["names"])==current.names
                    and tuple(f["ids"])==current.ids and np.array_equal(f["sizes"],current.gate.counts),
                    "Unmatched feature and rule files")
            from .sequence_snapshot import prefixes
            for model,w in zip(prefixes(current),f["rules"],strict=True):
                seq._append(model,w)
        return seq

    def verify_claim(self,feature,name,*,space):
        require(space==parent.SPACE and feature.shape==(parent.DEPTH,320),
                "Expected one aligned PAMF descriptor")
        j=self.names.index(name)
        values=[]
        for bank,w in self.stages:
            if j >= len(bank.names):
                continue
            s,_,_,z=bank.gate.full(feature[None])
            plane=bank.table(s,z)[0,j,2]
            pair=margins(bank.gate.x,feature[None],w)[0,j,4]
            values.append(float(plane+np.tanh(.5*pair)))
        require(np.isfinite(values).all(),"Invalid single decision")
        score=min(values)
        return dict(candidate=name,margin=score,accepted=score>=0,output=name if score>=0 else None)


def run(path, config):
    import torch
    from experiments.pamf_phase2_practical.scalr_pilot import runtime, _freeze
    from experiments.pamf_phase2_practical.r42_suite_worker import _restore, head_columns
    from experiments.pamf_phase2_practical.features import load_G
    from .predict import check
    c,rt,root=runtime(config)
    check_config(c)
    require(path=="osr" and c["verifier"]=="aligned_uncertainty","Wrong verifier")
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

    def extract(a):
        return parent.extract(a,_restore(engine,a,"cuda:0",c["batch"],True),encode)

    probe=np.random.default_rng(90).normal(size=(1,2,256)).astype("f")
    require(np.isfinite(extract(probe)).all(),"Invalid frozen model")
    print("UNCERTAINTY_SMOKE_PASS",flush=True)
    seq,records=Bank(),[]
    for n,sid in zip(c["stages"],c["splits"],strict=True):
        f=base/f"state-{n}.npz"
        bank=parent.Membership.load(f)
        require(len(bank.names)==n,"Incorrect support count")
        tic=perf_counter()
        info=seq.register(bank)
        duration=perf_counter()-tic
        file=dst/f.name
        seq.save(file)
        seq=Bank.load(file,f)
        times=[]
        for _ in range(6):
            tic=perf_counter()
            seq.verify_claim(extract(probe)[0],seq.names[0],space=parent.SPACE)
            torch.cuda.synchronize()
            times.append((perf_counter()-tic)*1000.)
        records.append(dict(classes=n,split=sid,added=source["records"][len(records)]["added"],
                support_feature_s=0.,fit_s=duration,state_bytes=f.stat().st_size+file.stat().st_size,
                incremental_state_bytes=file.stat().st_size,b1_median_ms=float(np.median(times[1:])),
                b1_p95_ms=float(np.quantile(times[1:],.95)),**info))
        print("UNCERTAINTY_FROZEN",n,duration,flush=True)

    with np.load(cap/"query.npz",allow_pickle=False) as f:
        require(set(f.files)=={"ids","iq"} and f["iq"].shape==(1728,2,256),"Invalid observations")
        ids=f["ids"]
        require(len(ids)==len(set(ids))==1728 and not set(ids).intersection(seq.ids),
                "Invalid query IDs")
        tic=perf_counter()
        q=extract(f["iq"])
        query_s=perf_counter()-tic
    print("PAIRED_FIELDS",len(ids),query_s,flush=True)
    table=None
    for row in records:
        n=row["classes"]
        tic=perf_counter()
        snapshot=Bank.load(dst/f"state-{n}.npz",base/f"state-{n}.npz")
        bank,w=snapshot.stages[-1]
        with np.load(base/f"choices-{n}.npz",allow_pickle=False) as f:
            require(str(f["space"])==parent.SPACE and str(f["split"])==row["split"]
                    and tuple(f["names"])==bank.names and np.array_equal(f["ids"],ids)
                    and not {"truth","y"}.intersection(f.files),"Unmatched R127 blind table")
            plane=f["claims"][:,:,2]
        scores=np.concatenate([margins(bank.gate.x,q[i:i+128],w) for i in range(0,len(q),128)])
        table=combine(table,plane,scores)
        require(np.allclose(scores[:1],margins(bank.gate.x,q[:1],w),rtol=1.e-6,atol=1.e-6),
                "Cross-query dependence")
        with (dst/f"choices-{n}.npz").open("xb") as f:
            np.savez(f,ids=ids,names=bank.names,split=row["split"],arms=ARMS,space=SPACE,scores=table)
        row.update(query_count=len(ids),decision_s=perf_counter()-tic)
        print("UNCERTAINTY_CHOICES",n,len(ids),flush=True)
    write(dst/"complete.json",dict(module=SPACE,path=path,records=records,truth_read=False,
          query_fit=False,model_seed=c["seed"],parent=c["parent"],support_and_blind_inputs=c["evidence_ref"],
          fields=FIELDS,single=SINGLE,query_features_s=query_s,gpu=os.environ["CUDA_VISIBLE_DEVICES"],
          peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__ == "__main__":
    run(*sys.argv[1:])
