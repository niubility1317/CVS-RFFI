"""Read only frozen PAMF models, R97 public observations and the aligned R127 blind scores."""
import os
import sys
from time import perf_counter

import numpy as np
from experiments.pamf_phase2_practical.io import read, require, write
from . import aligned_plane as parent
from .aligned_predict import check_config

BRANCHES = ('open_mean', 'open_tail')
SPACE = parent.SPACE + '-pamf-open-v1'
ARMS = ('plane_margin', *BRANCHES, 'mean_link', 'tail_link')
PRIMARY = 'tail_link'


def centers(x):
    v = x.mean(1)
    return v / np.linalg.norm(v, axis=-1, keepdims=True).clip(min=1e-8)


def similarity(q, proto):
    return np.einsum('qbd,nbd->qnb', q.astype(float), proto)


class Gallery:
    """Support-only five-fold calibration of each candidate's cosine to its own prototype."""
    def __init__(self, names, ids, x):
        self.names, self.ids = tuple(names), tuple(ids)
        n = len(names)
        require(n in (6,11,16,26) and len(set(names)) == n and len(ids) == len(set(ids)) == n*5
                and x.shape == (n,5,len(BRANCHES),64) and np.isfinite(x).all(), 'Invalid support')
        x = x.astype(float)
        self.x = x
        self.proto = centers(x)
        s = np.stack([similarity(x[:,i],centers(np.delete(x,i,axis=1))) for i in range(5)])
        same = np.arange(n)
        g = s[:,same,same].reshape(-1,len(BRANCHES))
        s[:,same,same] = -np.inf
        f = s.max(2).reshape(-1,len(BRANCHES))
        self.mid = (g.mean(0)+f.mean(0))/2
        self.scale = np.sqrt((g.var(0)+f.var(0))/2).clip(min=1e-6)

    def scores(self, q, plane):
        require(q.shape == (len(q),len(BRANCHES),64) and plane.shape == (len(q),len(self.names))
                and np.isfinite(q).all() and np.isfinite(plane).all(), 'Invalid probe')
        z = (similarity(q, self.proto) - self.mid)/self.scale
        return np.concatenate([plane[...,None], z, plane[...,None]+np.tanh(.5*z)],axis=2)

    def verify(self, q, name, plane_margin):
        j = self.names.index(name)
        cosine = float(q[-1].astype(float) @ self.proto[j,-1])
        value = float(plane_margin + np.tanh(.5*(cosine-self.mid[-1])/self.scale[-1]))
        require(np.isfinite(value), 'Nonfinite score')
        return dict(candidate=name, margin=value, accepted=value>=0)

    def save(self, file):
        with file.open('xb') as f:
            np.savez(f, space=SPACE, branches=BRANCHES, names=self.names, ids=self.ids, support=self.x)

    @classmethod
    def load(cls, file):
        with np.load(file,allow_pickle=False) as f:
            require(str(f['space']) == SPACE and tuple(f['branches']) == BRANCHES,'Version mismatch')
            return cls(f['names'],f['ids'],f['support'])


def run(path, config):
    import torch
    from experiments.pamf_ground.features import traces, load, to_numpy
    from experiments.pamf_phase2_practical.scalr_pilot import runtime, _freeze
    from .predict import check, take
    c,rt,root = runtime(config)
    check_config(c)
    require(path=='osr' and c['verifier']=='aligned_pamf' and c['predictive_model']=='pamf_open_v1',
            'Wrong matched task')
    cap = root.parent/c['aligned_run']/'open_capsule'
    check(read(cap/'manifest.json'),c)
    base = root.parent/c['evidence_ref']/path
    source = read(base/'complete.json')
    require(source['module']==parent.SPACE and not source['truth_read'] and not source['query_fit']
            and source['parent']==c['parent'] and source['model_seed']==c['seed']
            and [r['split'] for r in source['records']]==c['splits'], 'Wrong R127')
    dst = root/path
    dst.mkdir()
    reader,_,_ = _freeze(c,rt)
    nets = [load(root/'deploy'/(arm+'.npz'),'cuda:0') for arm in BRANCHES]

    @torch.no_grad()
    def extract(iq):
        h = traces(reader,iq,False,'cuda:0')
        return to_numpy(torch.stack([net(h) for net in nets],dim=1),np.float32)

    probe = np.random.default_rng(90).normal(size=(1,2,256)).astype('f')
    require(np.isfinite(extract(probe)).all(),'Bad frozen ground path')
    print('PAMF_OSR_SMOKE_PASS',flush=True)
    ids, names, x, records = [], [], [], []
    for n,sid in zip(c['stages'],c['splits'],strict=True):
        with np.load(cap/(sid+'.npz'),allow_pickle=False) as data:
            added,tx,iq = take(data,c,sid,len(names),n,ids)
        ids.extend(added)
        names.extend(tx)
        bank = parent.Membership.load(base/f'state-{n}.npz')
        require(bank.names==tuple(names) and bank.ids==tuple(ids) and bank.space==parent.SPACE,
                'R127 enrollment does not match')
        tic = perf_counter()
        x.append(extract(iq))
        mid = perf_counter()
        gallery = Gallery(names,ids,np.concatenate(x).reshape(n,5,len(BRANCHES),64))
        elapsed = perf_counter()-mid
        file = dst/f'state-{n}.npz'
        gallery.save(file)
        gallery = Gallery.load(file)
        times = []
        for _ in range(6):
            start = perf_counter()
            gallery.verify(extract(probe)[0],names[0],0.)
            torch.cuda.synchronize()
            times.append((perf_counter()-start)*1000)
        records.append(dict(classes=n,split=sid,added=len(added),support_feature_s=mid-tic,fit_s=elapsed,
            incremental_state_bytes=file.stat().st_size,incremental_b1_median_ms=float(np.median(times[1:])),
            incremental_b1_p95_ms=float(np.quantile(times[1:],.95)),mid=gallery.mid.tolist(),
            scale=gallery.scale.tolist()))
        print('PAMF_OSR_FROZEN',n,elapsed,flush=True)
    with np.load(cap/'query.npz',allow_pickle=False) as f:
        require(set(f.files)=={'ids','iq'} and f['iq'].shape==(1728,2,256),'Wrong public observations')
        qids = f['ids']
        require(len(qids)==len(set(qids))==1728 and not set(qids).intersection(ids),'Invalid query IDs')
        tic = perf_counter()
        q = extract(f['iq'])
        seconds = perf_counter()-tic
    for row in records:
        n = row['classes']
        gallery = Gallery.load(dst/f'state-{n}.npz')
        with np.load(base/f'choices-{n}.npz',allow_pickle=False) as f:
            require(str(f['space'])==parent.SPACE and str(f['split'])==row['split']
                    and tuple(f['names'])==gallery.names and np.array_equal(f['ids'],qids)
                    and not {'truth','y'}.intersection(f.files),'Wrong blind table')
            plane = f['claims'][:,:,2]
        tic = perf_counter()
        table = gallery.scores(q,plane)
        check_one = gallery.verify(q[0],names[0],plane[0,0])
        require(abs(table[0,0,-1]-check_one['margin'])<1e-7,'Wrong single-claim inference')
        row.update(query_count=len(qids),decision_s=perf_counter()-tic)
        with (dst/f'choices-{n}.npz').open('xb') as f:
            np.savez(f,ids=qids,names=gallery.names,split=row['split'],arms=ARMS,space=SPACE,scores=table)
        print('PAMF_OSR_CHOICES',n,len(q),flush=True)
    write(dst/'complete.json',dict(module=SPACE,path=path,records=records,truth_read=False,
          query_fit=False,model_seed=c['seed'],parent=c['parent'],support_and_blind_inputs=c['evidence_ref'],
          query_features_s=seconds,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
          peak_cuda_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=='__main__':
    run(*sys.argv[1:])
