"""Support-only, nomination-independent bank for the compensated WiSig window."""
from dataclasses import dataclass
import numpy as np

SPACE = "pamf-trisig-e50-c8-raw-dura-crop24-fields-v1"
BLOCKS = ("z_id", "t_emb", "f_emb", "pa_local", "reference", "sig_views")
DIMS = (320, 320, 320, 320, 320, 672)
WIDTH = 2 * sum(DIMS)
FIELDS = ("time_freq", "pa", "reference", "sig")
ARMS = ("raw_id", "dura_id", *FIELDS, "raw_fields", "restored_fields",
        "paired_cos", "within_fixed", "within_global", "within_local", "local_member")
PRIMARY = "within_local"


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def field_kernels(x, q, shrink):
    """Class-centred cosine. Downweight shared within-class directions by Woodbury."""
    n, k, dim = x.shape
    center = x.mean((0, 1))
    centers, probes = x.mean(1) - center, q - center
    if not shrink:
        return unit(probes) @ unit(centers).T
    residual = (x - x.mean(1, keepdims=True)).reshape(n*k, dim)
    gram = residual @ residual.T
    # Ridge equal to mean nontrivial residual energy; all estimated on support.
    ridge = max(float(np.trace(gram)) / (n * (k-1)), 1e-10)
    solve = np.linalg.solve(gram + ridge*np.eye(n*k), residual)
    adjusted = centers - (centers @ residual.T) @ solve
    cc = (centers * adjusted).sum(1)
    qq = (probes**2).sum(1) - ((probes @ residual.T) * (probes @ solve.T)).sum(1)
    return (probes @ adjusted.T) / np.sqrt(np.maximum(qq[:, None], 1e-12) *
                                          np.maximum(cc[None], 1e-12))


def evidence(x, q):
    cuts = np.cumsum(DIMS * 2)[:-1]
    blocks = list(zip(np.split(x, cuts, axis=2), np.split(q, cuts, axis=1)))
    plain = [field_kernels(u, v, False) for u, v in blocks]
    def mix(scores):
        z,t,f,p,r,s = scores
        return np.stack(((t+f)*.5,p,r,s), axis=-1)
    raw, rec = mix(plain[:6]), mix(plain[6:])
    joint = (raw+rec)*.5
    # A shrinkage matrix is fitted separately to each block, never to probes.
    sh = [field_kernels(u,v,True) for i,(u,v) in enumerate(blocks) if i % 6 != 0]
    score = .5 * (mix([None]+sh[:5])+mix([None]+sh[5:])).mean(2)
    return np.concatenate([np.stack([plain[0],plain[6]],axis=2),joint,
                           np.stack([raw.mean(2),rec.mean(2),joint.mean(2),score],axis=2)],axis=2)


@dataclass(frozen=True)
class Bank:
    names: tuple
    support: np.ndarray
    global_cut: np.ndarray
    first_cut: float
    local_cut: np.ndarray

    @classmethod
    def register(cls, names, support, previous=None):
        names = tuple(names)
        a = np.asarray(support, dtype=np.float64)
        if not names or a.shape != (len(names),5,WIDTH) or not np.isfinite(a).all():
            raise ValueError("Five finite aligned support vectors per new identity required")
        if previous is not None:
            names = previous.names + names
            a = np.concatenate((previous.support, a))
        n = len(names)
        if len(set(names))!=n or n<2:
            raise ValueError("Duplicate or insufficient identities")
        # Remove the entire held position for all classes before fitting transforms.
        folds = [evidence(np.delete(a, j, axis=1), a[:,j])[np.arange(n),np.arange(n)]
                 for j in range(5)]
        positive = np.stack(folds, axis=1)
        global_cut = np.quantile(positive.reshape(-1,10),.10,axis=0)
        first = previous.first_cut if previous else float(global_cut[-1])
        # Reliability of each class shrinks towards the pooled support model.
        offsets = positive[:,:,-1].mean(1) - positive[:,:,-1].mean()
        local = global_cut[-1] + offsets / 3.
        return cls(names,a,global_cut,first,local)

    def margins(self, q):
        q = np.asarray(q, dtype=np.float64)
        if q.ndim!=2 or q.shape[1]!=WIDTH or not np.isfinite(q).all():
            raise ValueError("Invalid aligned query")
        scores = evidence(self.support,q)
        local = scores[:,:,-1] - self.local_cut
        member = np.broadcast_to(local.max(1,keepdims=True),local.shape)
        return np.concatenate([scores[:,:,:9]-self.global_cut[:9],
                   np.stack([scores[:,:,-1]-self.first_cut, scores[:,:,-1]-self.global_cut[-1],
                             local, member],axis=2)],axis=2)

    def verify(self, feature, name, *, space):
        if space!=SPACE or feature.shape!=(WIDTH,):
            raise ValueError("Expected one matching feature")
        v = float(self.margins(feature[None])[0,self.names.index(name),ARMS.index(PRIMARY)])
        return dict(candidate=name,margin=v,accepted=v>=0,output=name if v>=0 else None)

    def save(self,path):
        with path.open("xb") as f:
            np.savez(f,space=SPACE,names=self.names,support=self.support,global_cut=self.global_cut,
                     first_cut=self.first_cut,local_cut=self.local_cut)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            names=tuple(f['names'].tolist())
            keys=('support','global_cut','first_cut','local_cut')
            if (str(f['space'])!=SPACE or len(names)!=len(set(names))
                or f['support'].shape!=(len(names),5,WIDTH) or f['global_cut'].shape!=(10,)
                or f['local_cut'].shape!=(len(names),) or f['first_cut'].shape!=()
                or any(not np.isfinite(f[a]).all() for a in keys)):
                raise ValueError("Incompatible OSR state")
            return cls(names,f['support'],f['global_cut'],float(f['first_cut']),f['local_cut'])
