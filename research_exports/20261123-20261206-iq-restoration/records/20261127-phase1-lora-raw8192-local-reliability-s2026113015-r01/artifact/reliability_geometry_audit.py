"""Source-only ablation of native information outside the fixed W24 frontend."""

import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu


class W24Projection:
    """Orthogonally retain the row space of the existing linear W24 aperture."""

    def __init__(self, tracker):
        idx, taps, edge = [np.asarray(a.detach().cpu().tolist())
                           for a in (tracker.indices,tracker.taps,tracker.edges)]
        out = np.arange(8*432).reshape(8,432)
        rows = np.concatenate((np.broadcast_to(out[:,:384,None],idx.shape).ravel(),out[:,384:].ravel()))
        cols = np.concatenate((idx.ravel(),edge.ravel()))
        values = np.concatenate((np.broadcast_to(taps,idx.shape).ravel(),np.ones(edge.size)))
        self.aperture = csr_matrix((values,(rows,cols)),shape=(8*432,8192),dtype=np.float64)
        self.aperture.eliminate_zeros()
        self.adjoint = self.aperture.T
        self.solve = splu((self.aperture@self.adjoint).tocsc())

    def project(self, raw):
        waves = raw.T.astype(np.complex128)
        coefs = self.aperture @ waves
        variables = self.solve.solve(np.column_stack((coefs.real,coefs.imag)))
        restored = self.adjoint @ variables
        n = len(raw)
        base = (restored[:,:n]+1j*restored[:,n:]).T.astype(np.complex64)
        return np.ascontiguousarray(base)


if __name__ == '__main__':
    project = Path.cwd()
    name = sys.argv[1]
    release = project/'releases'/f'{name}-release'
    rt = json.loads((release/'runtime.json').read_bytes())
    reference = Path(rt['w24_release_root'])
    os.chdir(reference)
    sys.path.insert(0,str(reference))
    package = importlib.import_module('experiments.pamf_lora_main')
    package.__path__.append(str(release/'experiments/pamf_lora_main'))
    from experiments.pamf_lora_main import w24_joint_pamf as joint


    from scipy.stats import rankdata,spearmanr
    from experiments.pamf_lora_main.w24_factor_audit import trace_components
    from experiments.pamf_lora_main.w24_observed_dose import WAVEFORM_NAMESPACE

    contract, _, _, tracker = joint.boot(rt,'cpu')
    src=Path(rt['source_root'])
    raw,receivers,_,_=joint.source_role(src,contract,'U_s')
    ix=np.concatenate([np.flatnonzero(receivers==r)[-20:-4] for r in joint.SOURCE])
    assert len(ix)==80
    p=W24Projection(tracker)
    leverage=np.zeros(8192)
    for start in range(0,8192,128):
        basis=p.aperture[:,start:start+128].toarray()
        leverage[start:start+128]=(basis*p.solve.solve(basis)).sum(0)
    assert leverage.min()>-1e-7 and leverage.max()<1+1e-7
    block=leverage.reshape(8,16,64).mean(-1)
    rows={}

    def correlations(a,b):
        length=a.shape[-1]
        a=rankdata(a,axis=-1)-(length+1)/2
        b=rankdata(b,axis=-1)-(length+1)/2
        return np.sum(a*b,axis=-1)/np.maximum(np.sqrt(np.sum(a*a,axis=-1)*np.sum(b*b,axis=-1)),1e-12)
    for view in joint.VIEWS[1:]:
        triplets=[trace_components(raw[i],view,receivers[i],int(i),WAVEFORM_NAMESPACE) for i in ix]
        observed,_,noise=[np.stack(x) for x in zip(*triplets,strict=True)]
        expected=np.stack([joint.source_receive(view,(int(i),receivers[i],raw[i])) for i in ix])
        np.testing.assert_allclose(expected,observed,rtol=2e-6,atol=1e-7)
        q=(observed-p.project(observed)).reshape(-1,8,16,64)
        v=p.project(noise).reshape(-1,8,16,64)
        rms=np.mean(np.abs(observed.reshape(-1,8,1024))**2,axis=-1,keepdims=True)
        qpower=np.mean(np.abs(q)**2,axis=-1)/np.maximum(rms,1e-12)
        vpower=np.mean(np.abs(v)**2,axis=-1)/np.maximum(rms,1e-12)
        qrank=rankdata(qpower,axis=-1)-8.5
        vrank=rankdata(vpower,axis=-1)-8.5
        inside=np.sum(qrank*vrank,axis=-1)/np.maximum(
          np.sqrt(np.sum(qrank**2,axis=-1)*np.sum(vrank**2,axis=-1)),1e-12)
        pooled=spearmanr(qpower.mean(-1).flatten(),vpower.mean(-1).flatten()).statistic
        corrected=correlations(qpower/(1-block),vpower/block)
        interior=correlations(qpower[...,1:-1],vpower[...,1:-1])
        flat=correlations(qpower,vpower)
        np.testing.assert_allclose(flat,inside)
        rows[view]=dict(chirp_pooled=float(pooled),within_chirp_q10_q50_q90=np.quantile(inside,[.1,.5,.9]).tolist(),
                        leverage_normalized_q10_q50_q90=np.quantile(corrected,[.1,.5,.9]).tolist(),
                        interior_only_q10_q50_q90=np.quantile(interior,[.1,.5,.9]).tolist())
    print(json.dumps(dict(n_source=len(ix),role='U_s',source_truth_reads=0,target_reads=0,
                          evidence='isolated lawful source additive-noise oracle used only to score a receive-only cue',
                          block_samples=64,visible_retention_by_block=block.tolist(),rows=rows)))
