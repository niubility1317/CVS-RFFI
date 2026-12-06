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

    from experiments.pamf_lora_main import w24_native_training as native

    raw_tracker=native.task_model(None,'cpu').tracker
    diag=np.eye(8)[None]
    uniform=(1-diag)/7
    rows={}
    for view in joint.VIEWS[1:]:
        triplets=[trace_components(raw[i],view,receivers[i],int(i),WAVEFORM_NAMESPACE) for i in ix]
        observed,signal,noise=[np.stack(x) for x in zip(*triplets,strict=True)]
        expected=np.stack([joint.source_receive(view,(int(i),receivers[i],raw[i])) for i in ix])
        np.testing.assert_allclose(expected,observed,rtol=2e-6,atol=1e-7)
        z=torch.tensor(observed.reshape(-1,8,1024).tolist(),dtype=torch.complex64)
        with torch.no_grad():
            _,rot,*_=raw_tracker.track(torch.stack((z.real,z.imag),dim=2))
        physical=np.asarray(rot.tolist())
        rms=np.mean(np.abs(observed.reshape(-1,8,1024))**2,axis=-1,keepdims=True)**.5
        aligned=p.project(noise).reshape(-1,8,1024)/(physical*rms)
        aligned_signal=p.project(signal).reshape(-1,8,1024)/(physical*rms)
        q=(observed-p.project(observed)).reshape(-1,8,1024)/rms
        qpower=np.mean(np.abs(q)**2,axis=-1)
        vpower=np.mean(np.abs(aligned)**2,axis=-1)
        qr=rankdata(qpower,axis=-1)-4.5
        vr=rankdata(vpower,axis=-1)-4.5
        rank=np.sum(qr*vr,axis=-1)/np.maximum(np.sqrt(np.sum(qr**2,axis=-1)*np.sum(vr**2,axis=-1)),1e-12)
        normalized=(qpower/np.maximum(np.median(qpower,axis=-1,keepdims=True),1e-7)).clip(.25,4)
        inv=(1-diag)/normalized[:,None,:]
        weight=inv/inv.sum(-1,keepdims=True)
        pnoise=[np.mean(np.abs(k@aligned)**2,axis=(1,2)) for k in (uniform,weight)]
        joint_ideal=aligned+aligned_signal
        risks=[np.mean(np.abs(k@joint_ideal-aligned_signal)**2,axis=(1,2)) for k in (uniform,weight)]
        spread=10*np.log10(qpower.max(-1)/np.maximum(qpower.min(-1),1e-10))
        rows[view]=dict(within_packet_q_vs_noise_rank_q50=float(np.median(rank)),q_power_db_spread_q50=float(np.median(spread)),
                        actual_reference_noise_change_db_q50=float(np.median(10*np.log10(pnoise[1]/pnoise[0]))),
                        actual_signal_error_change_db_q50=float(np.median(10*np.log10(risks[1]/risks[0]))))
    print(json.dumps(dict(n_source=len(ix),role='U_s',source_truth_reads=0,target_reads=0,
                          evidence='isolated source noise and clean trace for reference-risk diagnosis only',rows=rows)))
