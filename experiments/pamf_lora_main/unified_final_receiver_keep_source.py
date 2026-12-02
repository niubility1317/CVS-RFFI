"""Matched source screen of low-urban receiver protection in the final IQ head."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from experiments.pamf_lora_main import unified_final_residual_fusion_source as base
from experiments.pamf_lora_main.dura_real_gain_fit import WISIG_CACHE
from experiments.pamf_lora_main.unified_final_receiver_keep import PROTECTION_WEIGHT


RUN = '20261202-phase1-unified-practical-receiver-keep-source-s2026122397-r01'
MODULE = 'experiments.pamf_lora_main.unified_final_receiver_keep_source'
STATUS = 'SOURCE_PRACTICAL_RECEIVER_KEEP'
PARENT_COMMIT = '06346e2879f49377c3dd5c202971ebb7c44bf76e'
READOUTS = ('receiver_radial','receiver_complex')
MODES = (*base.MODES,*READOUTS)
CONTROLS = ('full','other','half_strength_merge',*base.READOUTS)
GPUS = base.GPUS
read,stage,route,lag = base.read,base.stage,base.route,base.lag


def spec(runtime):
    rt=read(runtime)
    project,root=Path(rt['project']),Path(rt['run_root'])
    if rt['run_id']!=RUN or root!=project/'runs'/RUN:
        raise ValueError('Expected the registered receiver-protection run')
    return rt,project,root


def receiver_ids(project,side,ids):
    fit,_=stage.cache.previous.fit_and_used(np.asarray(ids))
    if side=='lora':
        source=lag.parent.gain.validation.lora_source(project)
        with np.load(source/'U_s_metadata.npz',allow_pickle=False) as data:
            if 'y' in data.files or not np.array_equal(ids,np.arange(len(data['ids']))):
                raise ValueError('Expected the blind LoRa U source order')
            receivers=data['rx_i'][fit]
        expected=(0,1,2,3,4)
    elif side=='wisig':
        source=project/'runs'/WISIG_CACHE/'cache'/'train'
        roles=np.load(source/'roles.npy',mmap_mode='r',allow_pickle=False)
        if not np.all(roles[fit]=='U_s'):
            raise ValueError('A selected WiSig receiver row is outside blind U')
        receivers=np.load(source/'rx.npy',mmap_mode='r',allow_pickle=False)[fit]
        expected=(1,3,4,6,8)
    else:
        raise ValueError('Expected a registered source dataset')
    if receivers.dtype.kind not in 'iu' or tuple(np.unique(receivers))!=expected:
        raise ValueError('Expected all five registered source receivers in the fixed fit rows')
    return receivers


def fit_frozen(folder,side,code):
    base.fit_frozen(folder,side,code)
    proof=read(folder/'fit.json')['receiver_protection']
    if proof['weight']!=PROTECTION_WEIGHT or len(proof['pools'])!=5:
        raise ValueError('Missing the matched five-receiver protection fit')


def worker(runtime,side):
    rt,project,root=spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES')!=str(GPUS[side]):
        raise ValueError('Unexpected GPU for receiver-protection training')
    if not (project/'runs'/lag.CACHE_RUN/side/'source-u-contexts.pt').is_file():
        raise FileNotFoundError('Expected the registered source U cache')
    base.numerical_policy()
    torch.manual_seed(base.SEED)
    source,ids,spawn=route.joint.window_screen.source_with_spawn_path(rt,side)
    receivers=receiver_ids(project,side,ids)
    fixed,teacher=route.load_model(project,side,'cuda'),route.joint.source_teacher(rt,side)
    anchor=stage.matched.stage.load_anchor(project,side)
    folder=root/side
    model=base.fit(rt,project,side,source,ids,spawn,fixed,anchor,teacher,receivers=receivers)
    fit_frozen(folder,side,rt['code_commit'])
    parent=project/'runs'/base.RUN
    if read(parent/'state.json')['status']!=f'{base.STATUS}_SCORED':
        raise ValueError('Expected the frozen same-seed no-protection trials')
    controls=base.frozen(parent,side,PARENT_COMMIT)
    base.predict(rt,project,folder,side,model,teacher,controls,base.MODES,READOUTS,
                 reference_run=base.RUN,case_log='RECEIVER_KEEP_SOURCE_CASE')


def frozen(root,side,code):
    fit_frozen(root/side,side,code)
    return stage.matched.frozen(root,side,code,modes=MODES,steps=base.STEPS,cases=stage.VIEWS,count=stage.COUNT)


def score(runtime):
    rt,project,root=spec(runtime)
    base.write_scores(rt,project,root,STATUS,frozen,MODES,READOUTS,CONTROLS)


def dispatch(runtime):
    base.dispatch_run(runtime,spec,RUN,MODULE,STATUS,frozen,READOUTS)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='action',required=True)
    for action in ('dispatch','worker','score'):
        command=commands.add_parser(action)
        command.add_argument('runtime',type=Path)
        if action=='worker':
            command.add_argument('side',choices=tuple(GPUS))
    args=vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)
