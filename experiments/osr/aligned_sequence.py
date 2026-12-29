"""Independent WiSig membership with a non-expanding region for each registered name."""
import os
import sys
from time import perf_counter
import numpy as np
from experiments.pamf_phase2_practical.io import require, read, write
from . import aligned_plane as parent, aligned_transfer as swap
from . import band_span, named_views, partial_identity
from .aligned_predict import check_config

SPACE = parent.SPACE + "-sequence-v1"
ARMS = ("exact_offset", "plane_margin", "paired", "birth_plane", "locked_plane",
        "locked_paired", "gain_only", "local_gain", "locked_gain", "pool_gain")
PRIMARY = "locked_gain"


def gain_features(z):
    """Positive log residual reduction of a name, and the leading other name."""
    require(z.ndim == 3 and z.shape[1] == 6 and z.shape[2] >= 2 and np.isfinite(z).all(),
            "Invalid partial responses")
    gain = -.5 * np.log1p(-np.clip(z, 0., 1.-1.e-8)**2)
    return named_views.pairs(gain)[1]


def calibrate(gram):
    """One held support position per name. Fit genuine vs hardest absent-name match."""
    size = gram.shape[-1]
    require(size >= 20 and size % 5 == 0 and gram.shape == (6,size,size)
            and np.isfinite(gram).all(), "Incomplete five-shot kernel bank")
    n = size//5
    indices = np.arange(size).reshape(n,5)
    pos, neg = [], []
    for f in range(5):
        probes = indices[:,f]
        bank = np.delete(indices, f, axis=1)
        # Same bank size in both conditions. Use all genuine removals with equal weight.
        for omitted in range(n):
            present = np.delete(np.arange(n), omitted)
            keep = bank[present].ravel()
            z = partial_identity.responses(band_span.fit(gram[:,keep][:,:,keep], 4),
                                           gram[:,probes][:,:,keep], gram[:,probes,probes])
            x = gain_features(z)
            pos.append(x[present,np.arange(n-1)])
            null = x[omitted]
            strength = null[:,:6].sum(1)
            neg.append(null[strength == strength.max()].mean(0))
    return named_views.fit_views(np.concatenate(pos), np.stack(neg), n)


def correction(z, rule):
    require(rule.shape == (14,) and np.isfinite(rule).all(), "Missing gain model")
    return np.tanh(.5 * (gain_features(z) @ rule[:12] + rule[12]))


def extend(previous, plane, paired, gain, offset):
    """Matrices are [independent probe, name]. Reconsider only names already present."""
    require(plane.ndim == 2 and plane.shape == paired.shape == gain.shape and
            offset.shape == (len(plane),), "Inconsistent response matrices")
    current = plane + gain
    birth, locked, pair_lock, joint = (a.copy() for a in (plane,plane,paired,current))
    if previous is not None:
        k = previous.shape[1]
        require(previous.shape == (len(plane),k,len(ARMS)) and k < plane.shape[1],
                "Missing prefix or reordered records")
        birth[:,:k] = previous[:,:,ARMS.index("birth_plane")]
        for key, dest in (("locked_plane",locked), ("locked_paired",pair_lock), (PRIMARY,joint)):
            dest[:,:k] = np.minimum(dest[:,:k], previous[:,:,ARMS.index(key)])
    pooled = np.broadcast_to(joint.max(axis=1,keepdims=True),joint.shape)
    table = np.stack([np.broadcast_to(offset[:,None],plane.shape),plane,paired,
                      birth,locked,pair_lock,gain,current,joint,pooled],axis=2)
    require(np.isfinite(table).all(), "Non-finite membership decision")
    return table


class Sequence:
    """A deployment bank. Only the plane parent states and the compact rules are needed."""
    def __init__(self):
        self.stages = []
        self.names = ()
        self.ids = ()

    def _append(self, model, rule):
        k = len(self.names)
        require(model.space == parent.SPACE and model.version == parent.VERSION and
                model.names[:k] == self.names and model.ids[:len(self.ids)] == self.ids and
                len(model.names) > k and rule.shape == (14,) and np.isfinite(rule).all(),
                "Incompatible enrollment prefix")
        self.stages.append((model,rule))
        self.names, self.ids = model.names, model.ids

    def register(self, model):
        """Accept the newly registered full parent state. No query-side inputs."""
        self._append(model, calibrate(model.gate.gram))

    def save(self, path):
        require(self.stages, "Empty enrollment")
        with path.open("xb") as f:
            np.savez(f,space=SPACE,names=self.names,ids=self.ids,
                     sizes=[len(m.names) for m,_ in self.stages],
                     rules=np.stack([w for _,w in self.stages]))

    @classmethod
    def load(cls, path, bank_dir):
        seq = cls()
        with np.load(path,allow_pickle=False) as f:
            require(str(f["space"]) == SPACE and len(f["sizes"]) > 0, "Wrong sequence version")
            for n,w in zip(f["sizes"],f["rules"],strict=True):
                model = parent.Membership.load(bank_dir/f"state-{n}.npz")
                require(len(model.names)==n, "Wrong bank size")
                seq._append(model,w)
            require(seq.names == tuple(f["names"]) and seq.ids == tuple(f["ids"]),
                    "Wrong support bank")
        return seq

    def verify_claim(self, feature, name, *, space):
        require(space == parent.SPACE and feature.shape == (parent.DEPTH,320),
                "Expected one aligned feature")
        k = self.names.index(name)
        margins = []
        for model,w in self.stages:
            if k >= len(model.names):
                continue
            s,_,_,z = model.gate.full(feature[None])
            v = model.table(s,z)[0,k,2] + correction(z[:,:6],w)[0,k]
            margins.append(float(v))
        require(np.isfinite(margins).all(), "Invalid claim evidence")
        score = min(margins)
        return dict(candidate=name,margin=score,accepted=score>=0,output=name if score>=0 else None)


def run(path, config):
    import torch
    from experiments.pamf_phase2_practical.scalr_pilot import runtime, _freeze
    from experiments.pamf_phase2_practical.r42_suite_worker import _restore, head_columns
    from experiments.pamf_phase2_practical.features import load_G
    from .predict import check
    c,rt,root = runtime(config)
    check_config(c)
    require(c["verifier"]=="aligned_sequence" and path=="osr", "Wrong sequence configuration")
    check(read(root.parent/c["aligned_run"]/"open_capsule/manifest.json"),c)
    base, prior = [root.parent/c[key]/path for key in ("evidence_ref","paired_ref")]
    for directory,space in ((prior,swap.SPACE),(base,parent.SPACE)):
        source = read(directory/"complete.json")
        require(source["module"]==space and not source["truth_read"] and not source["query_fit"]
                and source["parent"]==c["parent"] and source["model_seed"]==c["seed"]
                and [r["split"] for r in source["records"]]==c["splits"], "Wrong source")
    dst = root/path
    dst.mkdir()
    reader,bridge,_ = _freeze(c,rt)
    engine = load_G(rt,"cuda:0")
    columns = head_columns(read(rt["source_contract"])["classes"],rt["old_classes"])

    def encode(x,restored):
        f,extra = parent.encode(reader,x,"cuda:0",c["batch"])
        return bridge.transform(f,restored=restored,old_columns=columns),f,extra

    def extract(a):
        return parent.extract(a,_restore(engine,a,"cuda:0",c["batch"],True),encode)[0]

    probe = np.random.default_rng(90).normal(size=(1,2,256)).astype("f")
    require(np.isfinite(extract(probe)).all(), "Invalid frozen model")
    print("SEQUENCE_SMOKE_PASS",flush=True)
    seq, records, stored = Sequence(), [], 0
    for n,sid in zip(c["stages"],c["splits"],strict=True):
        f = base/f"state-{n}.npz"
        model = parent.Membership.load(f)
        require(len(model.names)==n, "Unexpected membership size")
        tic = perf_counter()
        seq.register(model)
        duration = perf_counter()-tic
        file = dst/f.name
        seq.save(file)
        seq = Sequence.load(file,base)
        stored += f.stat().st_size
        times = []
        for _ in range(6):
            tic = perf_counter()
            seq.verify_claim(extract(probe),seq.names[0],space=parent.SPACE)
            torch.cuda.synchronize()
            times.append((perf_counter()-tic)*1000.)
        records.append(dict(classes=n,split=sid,added=source["records"][len(records)]["added"],
                support_feature_s=0.,fit_s=duration,state_bytes=stored+file.stat().st_size,
                incremental_state_bytes=file.stat().st_size,b1_median_ms=float(np.median(times[1:])),
                b1_p95_ms=float(np.quantile(times[1:],.95))))
        print("SEQUENCE_FROZEN",n,duration,flush=True)

    ids, table = None, None
    for (model,rule),row in zip(seq.stages,records,strict=True):
        n = row["classes"]
        tic = perf_counter()
        with np.load(base/f"choices-{n}.npz",allow_pickle=False) as a, \
             np.load(prior/f"state-{n}.npz",allow_pickle=False) as b:
            if ids is None:
                ids = a["ids"]
            require(str(a["space"])==parent.SPACE and str(b["space"])==swap.SPACE
                    and str(b["parent"])==c["evidence_ref"] and str(a["split"])==str(b["split"])==row["split"]
                    and model.names==tuple(a["names"])==tuple(b["names"])
                    and np.array_equal(ids,a["ids"]) and len(set(ids))==len(ids)==1728
                    and not set(ids).intersection(seq.ids) and not {"truth","y"}.intersection(a.files),
                    "Mismatched blind evidence or supports")
            z = a["predictive"]
            offset, plane = a["score"][:,4],a["claims"][:,:,2]
            require(np.allclose(model.table(a["score"][:1],z[:1])[0,:,2],plane[0]),
                    "Mismatched parent rule")
            pair = swap.score(z[:,:6],b["rules"])[:,:,2]
            change = correction(z[:,:6],rule)
            table = extend(table,plane,pair,change,offset)
            with (dst/f"choices-{n}.npz").open("xb") as f:
                np.savez(f,ids=ids,names=model.names,split=row["split"],arms=ARMS,space=SPACE,scores=table)
        row.update(query_count=len(ids),decision_s=perf_counter()-tic)
        print("SEQUENCE_CHOICES",n,len(ids),flush=True)
    write(dst/"complete.json",dict(module=SPACE,path=path,records=records,truth_read=False,
          query_fit=False,model_seed=c["seed"],parent=c["parent"],support_and_blind_inputs=c["evidence_ref"],
          gpu=os.environ["CUDA_VISIBLE_DEVICES"],peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__ == "__main__":
    run(*sys.argv[1:])
