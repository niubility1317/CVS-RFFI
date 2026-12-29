"""Directional response bias of registered WiSig templates, fitted from supports only."""
from dataclasses import dataclass
import os
import sys
from time import perf_counter

import numpy as np
from scipy.special import softmax
from experiments.pamf_phase2_practical.io import read, write, require
from . import aligned_plane as parent, band_span, named_plane, partial_identity
from .aligned_predict import check_config
from .sequence_snapshot import prefixes

SPACE = parent.SPACE + "-attraction-v1"
LOCAL = ("plane_margin", "column", "pair_only", "incoming", "reverse", "direction", "winner")
LOCK = ("plane_margin", "column", "incoming", "reverse", "direction")
ARMS = LOCAL + ("locked_plane", "locked_column", "locked_incoming", "locked_reverse",
                "locked_direction")
PRIMARY = "locked_incoming"


def decompose(d):
    """Two-way least squares with an unobserved diagonal and zero-sum effects."""
    a=np.asarray(d,dtype=float)
    n=a.shape[-1]
    require(n>=3 and a.shape[-2:]==(n,n), "Expected a square impostor response")
    valid=~np.eye(n,dtype=bool)
    require(np.isfinite(a[...,valid]).all(), "Missing off-diagonal value")
    x=np.where(valid,a,0.)
    mu=x.sum((-2,-1),keepdims=True)/(n*(n-1))
    r=x.sum(-1)/(n-1)-mu[...,0]
    c=x.sum(-2)/(n-1)-mu[...,0]
    h=1./(n-1)
    row=(r+h*c)/(1.-h*h)
    col=(c+h*r)/(1.-h*h)
    pair=np.where(valid,x-mu-row[...,None]-col[...,None,:],0.)
    return row,col,pair


def reliability(samples):
    """Subtract a fold-noise moment. Overlapping banks make this a shrinkage heuristic."""
    energy=np.mean(samples.mean(0)**2)
    noise=np.mean(samples.var(0,ddof=1))/len(samples)
    return float(max(0.,1.-noise/energy)) if energy>1.e-16 else 0.


@dataclass
class Effects:
    bias: np.ndarray
    residual: np.ndarray
    scale: float

    def check(self,n):
        require(self.bias.shape==(n,) and self.residual.shape==(n,n)
                and np.isfinite(self.bias).all() and np.isfinite(self.residual).all()
                and np.isfinite(self.scale) and self.scale>0, "Bad attraction model")


def estimate(d):
    require(d.ndim==3 and len(d)==5,"Expected one held-position table per shot")
    _,col,pair=decompose(d)
    a,b=reliability(col),reliability(pair)
    bias=a*col.mean(0)
    n=len(bias)
    valid=~np.eye(n,dtype=bool)
    centered=(d-bias)[:,valid].reshape(5,n,n-1)
    scale=max(float(np.sqrt(centered.var(2).mean())),1.e-8)
    rule=Effects(bias,b*pair.mean(0),scale)
    rule.check(n)
    return rule,dict(column_weight=a,pair_weight=b,scale=scale,
                     bias_rms=float(np.sqrt(np.mean(bias*bias))),
                     pair_rms=float(np.sqrt(np.mean(rule.residual[valid]**2))))


def calibrate(model):
    """Row i is disjoint from every reference: no sample of i is in the rival bank."""
    gram=model.gate.gram
    n=len(model.names)
    require(n>=4 and gram.shape==(6,n*5,n*5) and np.isfinite(gram).all(),
            "Expected six five-shot kernels")
    ix=np.arange(n*5).reshape(n,5)
    raw=np.zeros((5,n,n))
    rule=named_plane.rules(model.gate.params,n)
    for f in range(5):
        train=np.delete(ix,f,axis=1)
        for i in range(n):
            present=np.delete(np.arange(n),i)
            keep=train[present].ravel()
            g=gram[:,keep][:,:,keep]
            q=ix[i,f]
            cross=gram[:,q:q+1][:,:,keep]
            diag=gram[:,q:q+1,q]
            z=partial_identity.responses(band_span.fit(g,4),cross,diag)
            plane=named_plane.Constraints(g,4).scores(cross,diag)
            values=named_plane.all_claims(np.zeros(1),np.concatenate((z,plane),axis=1),rule)
            raw[f,i,present]=values[0,:,2]
    return estimate(raw)


def correct(plane,rule):
    """Rival i predicts the nuisance response at claim j. Never use j as its own rival."""
    require(plane.ndim==2 and np.isfinite(plane).all(),"Bad claim matrix")
    n=plane.shape[1]
    rule.check(n)
    corrected=plane-rule.bias
    # The common per-probe baseline drops out in softmax.
    logits=np.broadcast_to(corrected[:,None,:]/rule.scale,(len(plane),n,n))
    mask=np.eye(n,dtype=bool)
    valid=np.where(mask,-np.inf,logits)
    weight=softmax(valid,axis=2)
    tied=(valid==valid.max(2,keepdims=True))
    winner=tied/tied.sum(2,keepdims=True)
    incoming=(weight*rule.residual.T).sum(2)
    reverse=(weight*rule.residual).sum(2)
    hard=(winner*rule.residual.T).sum(2)
    return np.stack((plane,corrected,plane-incoming,corrected-incoming,corrected-reverse,
                     corrected+.5*(reverse-incoming),corrected-hard),axis=2)


def update(previous,plane,rule):
    local=correct(plane,rule)
    lock=local[:,:,[LOCAL.index(a) for a in LOCK]].copy()
    if previous is not None:
        n=previous.shape[1]
        require(previous.shape==(len(plane),n,len(ARMS)) and n<plane.shape[1],
                "Incorrect prefix")
        lock[:,:n]=np.minimum(lock[:,:n],previous[:,:,len(LOCAL):])
    return np.concatenate((local,lock),axis=2)


class Bank:
    """Current public feature bank plus historical nuisance summaries, with no classifier."""
    def __init__(self):
        self.stages=[]
        self.names=self.ids=()

    def _append(self,bank,rule):
        k=len(self.names)
        require(bank.space==parent.SPACE and bank.version==parent.VERSION and
                bank.names[:k]==self.names and bank.ids[:len(self.ids)]==self.ids and len(bank.names)>k
                and list(bank.gate.counts)==[len(b.names) for b,_ in self.stages]+[len(bank.names)],
                "Incompatible enrollment")
        rule.check(len(bank.names))
        self.names,self.ids=bank.names,bank.ids
        self.stages.append((bank,rule))

    def register(self,bank):
        rule,info=calibrate(bank)
        self._append(bank,rule)
        return info

    def save(self,path):
        require(self.stages,"Empty enrollment")
        payload={}
        for b,r in self.stages:
            n=len(b.names)
            payload[f"bias_{n}"]=r.bias
            payload[f"residual_{n}"]=r.residual
            payload[f"scale_{n}"]=r.scale
        with path.open("xb") as f:
            np.savez(f,space=SPACE,names=self.names,ids=self.ids,
                     sizes=[len(b.names) for b,_ in self.stages],**payload)

    @classmethod
    def load(cls,path,bank_file):
        seq=cls()
        current=parent.Membership.load(bank_file)
        with np.load(path,allow_pickle=False) as f:
            require(str(f["space"])==SPACE and tuple(f["names"])==current.names
                    and tuple(f["ids"])==current.ids and np.array_equal(f["sizes"],current.gate.counts),
                    "Unmatched feature and rule files")
            for bank in prefixes(current):
                n=len(bank.names)
                seq._append(bank,Effects(f[f"bias_{n}"],f[f"residual_{n}"],float(f[f"scale_{n}"])))
        return seq

    def verify_claim(self,feature,name,*,space):
        require(space==parent.SPACE and feature.shape==(parent.DEPTH,320),"Wrong aligned descriptor")
        j=self.names.index(name)
        values=[]
        for bank,rule in self.stages:
            if j>=len(bank.names):
                continue
            s,_,_,z=bank.gate.full(feature[None])
            plane=bank.table(s,z)[:,:,2]
            values.append(float(correct(plane,rule)[0,j,LOCAL.index("incoming")]))
        require(np.isfinite(values).all(),"Nonfinite decision")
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
    require(path=="osr" and c["verifier"]=="aligned_attraction","Wrong verifier")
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
    print("ATTRACTION_SMOKE_PASS",flush=True)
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
        print("ATTRACTION_FROZEN",n,duration,flush=True)

    ids=table=None
    for row in records:
        n=row["classes"]
        tic=perf_counter()
        snapshot=Bank.load(dst/f"state-{n}.npz",base/f"state-{n}.npz")
        bank,rule=snapshot.stages[-1]
        with np.load(base/f"choices-{n}.npz",allow_pickle=False) as f:
            if ids is None:
                ids=f["ids"]
            require(str(f["space"])==parent.SPACE and str(f["split"])==row["split"]
                    and tuple(f["names"])==bank.names and np.array_equal(f["ids"],ids)
                    and len(ids)==len(set(ids))==1728 and not set(ids).intersection(snapshot.ids)
                    and not {"truth","y"}.intersection(f.files),"Unmatched R127 blind table")
            plane=f["claims"][:,:,2]
            require(plane.shape==(len(ids),n),"Missing name score")
        previous=table
        table=update(previous,plane,rule)
        first=update(None if previous is None else previous[:1],plane[:1],rule)
        require(np.allclose(table[:1],first),"Cross-record dependence")
        with (dst/f"choices-{n}.npz").open("xb") as f:
            np.savez(f,ids=ids,names=bank.names,split=row["split"],arms=ARMS,space=SPACE,scores=table)
        row.update(query_count=len(ids),decision_s=perf_counter()-tic)
        print("ATTRACTION_CHOICES",n,len(ids),flush=True)
    write(dst/"complete.json",dict(module=SPACE,path=path,records=records,truth_read=False,
          query_fit=False,model_seed=c["seed"],parent=c["parent"],support_and_blind_inputs=c["evidence_ref"],
          gpu=os.environ["CUDA_VISIBLE_DEVICES"],peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=="__main__":
    run(*sys.argv[1:])
