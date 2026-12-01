"""Fit per-packet trust in observed IQ, real gain and physics-based edits."""

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_lora_main.dura_real_gain_cross_channel import PROFILES, render_native
from experiments.pamf_lora_main.dura_real_gain_unified_projected_output import ProjectedOutput, rms
from experiments.pamf_restoration.models import zero_output


FAMILIES = tuple(name for name in PROFILES if name!='practical')
NAMESPACE = 'source-unified-ten-family-v1'


class MultichannelFusion(ProjectedOutput):
    """Use the same three IQ candidates and one continuous mixing rule on both native grids."""
    def __init__(self, original, anchor):
        super().__init__(original,anchor)
        self.gate = nn.ModuleDict({
            'bands': nn.Sequential(nn.Conv1d(5,32,5,padding=2,padding_mode='circular'),nn.SiLU(),
                                   nn.Conv1d(32,32,3,padding=1,padding_mode='circular'),nn.SiLU()),
            'confidence': nn.Sequential(nn.Linear(39,48),nn.SiLU(),zero_output(nn.Linear(48,3))),
        })
        initial = torch.full((3,),.025)
        initial[1 if anchor=='real_gain' else 2] = .95
        self.register_buffer('starting_log_trust',initial.log())

    def mix(self, raw, local, restored, step):
        scale = rms(raw)
        normalized = raw/scale
        z = torch.fft.fft(torch.stack((raw,local,restored),dim=1),norm='ortho')
        power = F.adaptive_avg_pool1d(z.abs().square(),32)
        relative = (power / power[:,:1].mean(-1,keepdim=True).clamp_min(1e-12)).log1p()
        cross = (z[:,:1].conj()*z[:,1:]).real
        energy = (power[:,:1]*power[:,1:]).clamp_min(1e-24).sqrt()
        coherence = (F.adaptive_avg_pool1d(cross,32)/energy).clamp(-1.,1.)
        bands = self.gate['bands'](torch.cat((relative,coherence),dim=1)).mean(-1)
        temporal = [(normalized[:,lag:]*normalized[:,:-lag].conj()).mean(1,keepdim=True).abs()
                    for lag in (1,4,16)]
        global_features = [normalized.abs().amax(1,keepdim=True).log1p(),
                           rms((local-raw)/scale).log1p(), rms((restored-raw)/scale).log1p(),step,*temporal]
        trust = self.gate['confidence'](torch.cat((bands,*global_features),dim=1))
        trust = (trust+self.starting_log_trust).softmax(1)
        output = raw + trust[:,1:2]*(local-raw) + trust[:,2:3]*(restored-raw)
        return output, trust

    def recover(self, raw):
        restored,local,posterior,step = super().recover(raw)
        output,trust = self.mix(raw,local,restored,step)
        return output,local,posterior,trust


def source_condition_order(groups, seed):
    rng = np.random.default_rng(seed)
    conditions = np.empty(len(groups),dtype=object)
    for group in np.unique(groups):
        rows = np.flatnonzero(groups==group)
        order = rng.permutation(len(FAMILIES))
        for ordinal,row in enumerate(rows):
            family = FAMILIES[order[ordinal%len(order)]]
            profiles = PROFILES[family]
            view = profiles[(ordinal//len(order)+int(group))%len(profiles)]
            conditions[row] = f'{family}/{view}'
    return conditions.tolist()


def render_source(job):
    signal,dataset,case,key,session = job
    return render_native(signal,dataset,case,key=key,session=session,namespace=NAMESPACE)


def second_source_view(rt, clean, physical, groups, group_names, proof, *, smoke):
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import _select_channel_code
    from experiments.pamf_lora_main import dura_real_gain_unified_branch_refit as base

    release = Path(rt['release_root']).resolve()
    cases = source_condition_order(groups,proof['seed']+19)
    if smoke:
        # Exercise a non-Practical renderer through both real reader/recovery contracts.
        cases[0] = 'fractional_clock/stress'
    values = np.from_dlpack(clean.contiguous())
    jobs = ((signal,rt['dataset'],case,int(row),group_names[int(group)])
            for signal,case,row,group in zip(values,cases,physical,groups,strict=True))
    sys.path.insert(0,str(release))
    result = np.empty_like(values)
    with ProcessPoolExecutor(max_workers=2 if smoke else 4,mp_context=multiprocessing.get_context('spawn'),
                             initializer=_select_channel_code,initargs=(release/'code',)) as pool:
        for i,received in enumerate(pool.map(render_source,jobs,chunksize=32),1):
            result[i-1] = received
            if i%960==0 or i==len(values):
                print('MULTIFAMILY_SOURCE_RECEIVED',rt['dataset'],i,len(values),flush=True)
    proof['alternate_family_counts'] = {family:sum(x.startswith(family+'/') for x in cases) for family in FAMILIES}
    return torch.from_dlpack(result).to(base.DEVICE)
