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


    raw_tracker = native.task_model(None,'cpu').tracker

    def rotation(x):
        q=torch.tensor(x.reshape(-1,8,1024).tolist(),dtype=torch.complex64)
        with torch.no_grad():
            _,rot,coherence,*_=raw_tracker.track(torch.stack((q.real,q.imag),dim=2))
        return np.asarray(rot.tolist()),np.asarray(coherence.tolist())

    def q(x):
        return np.quantile(x,[.1,.5,.9,.99]).tolist()

    rows={}
    for view in joint.VIEWS[1:]:
        triplets=[trace_components(raw[i],view,receivers[i],int(i),WAVEFORM_NAMESPACE) for i in ix]
        observed,signal,noise=[np.stack(x) for x in zip(*triplets,strict=True)]
        expected=np.stack([joint.source_receive(view,(int(i),receivers[i],raw[i])) for i in ix])
        np.testing.assert_allclose(expected,observed,rtol=2e-6,atol=1e-7)
        partial,coh=rotation(observed)
        clean,clean_q=rotation(signal)
        slope=np.angle(partial[...,1]*partial[...,0].conj())*1e6/(2*np.pi)
        reference=np.angle(clean[...,1]*clean[...,0].conj())*1e6/(2*np.pi)
        measured_error=np.abs(slope-reference)
        consensus=np.median(slope,axis=1,keepdims=True)
        consensus_error=np.abs(consensus-reference)
        anchor_offset=np.abs(np.angle(partial[...,0]*clean[...,0].conj()))*180/np.pi
        reference_span=reference.max(1)-reference.min(1)
        rows[view]={'chirp_tracking_abs_Hz':q(measured_error),
                    'packet_median_abs_Hz':q(consensus_error),
                    'noiseless_reference_within_packet_Hz_spread':q(reference_span),
                    'carrier_anchor_abs_degrees':q(anchor_offset),
                    'fraction_gt_one_native_fft_bin':float(np.mean(measured_error>1e6/8192)),
                    'consensus_fraction_gt_one_bin':float(np.mean(consensus_error>1e6/8192)),
                    'coherence_observed':q(coh),'coherence_noiseless':q(clean_q)}
    print(json.dumps(dict(n_source=len(ix),role='U_s',source_truth_reads=0,target_reads=0,
                          evidence='lawful source simulated noiseless trace for isolated estimator diagnosis',rows=rows)))
