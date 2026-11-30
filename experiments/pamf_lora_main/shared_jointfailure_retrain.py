"""Retrain the fixed joint-failure fusion architecture on lawful source U."""

import argparse
import os
from pathlib import Path, PurePosixPath

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_fullfusion_run as base
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.shared_dura_realgain_run import dispatch as source_dispatch
from experiments.pamf_lora_main.shared_practical_urban_run import lora_cpu_iq, practical_pool
from experiments.pamf_lora_main.shared_scaledfrequency_run import SharedScaledFrequencyGain


SEED = 2026120113
STEPS = 1000
POOL = 4096
RUN = f'20261201-phase1-shared-jointfailure-retrain-s{SEED}-r01'
MODULE = 'experiments.pamf_lora_main.shared_jointfailure_retrain'
SIMULATION = {'lora': 'independent generic source IQ pairs', 'wisig': 'registered lawful source practical pairs'}
ANCESTORS = (base.LORA_GAIN, base.LORA_ACTION, base.WISIG_PARENT, base.WISIG_CACHE, base.WISIG_PACKET, base.PARENT)


def generic_pool(source, ids, smoke, positions_output):
    from experiments.pamf_lora_main.w24_native_dura import source_pair

    selected = np.random.default_rng(SEED+61).choice(ids, POOL, replace=False)
    gen = torch.Generator(device=DEVICE).manual_seed(SEED+63)
    clean = np.empty((len(selected), 8192), dtype=np.complex64)
    impaired = np.empty_like(clean)
    for start in range(0, len(selected), 64):
        part = slice(start, start+64)
        reference, received, _, _ = source_pair(as_complex(source[selected[part]]), gen)
        clean[part], impaired[part] = lora_cpu_iq(reference), lora_cpu_iq(received)
        if start == 0:
            smoke(clean[:16], impaired[:16])
    if not np.isfinite(clean).all() or not np.isfinite(impaired).all():
        raise ValueError('Nonfinite generic LoRa source pairs')
    with positions_output.open('xb') as stream:
        np.save(stream, selected, allow_pickle=False)
    unchanged = int(np.all(clean == impaired, axis=1).sum())
    return clean, impaired, dict(clean=unchanged, generic_impairment=len(selected)-unchanged)


def run_runtime(runtime):
    rt = read(runtime)
    if rt['run_id'] != RUN or Path(rt['run_root']) != Path(rt['project'])/'runs'/RUN:
        raise ValueError('Expected the registered joint-failure source run')
    return rt


def worker(runtime, dataset):
    rt = run_runtime(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the registered dataset GPU')
    if base.STEPS != STEPS:
        raise ValueError('The historical fixed training budget differs')
    selected = Path(rt['run_root'])/dataset/'u_positions.npy'

    def pool(source, ids, name, smoke):
        if name == 'lora':
            return generic_pool(source, ids, smoke, selected)
        return practical_pool(source, ids, name, smoke, seed=SEED, positions_output=selected)

    proof = dict(run_id=RUN, source_simulator=SIMULATION[dataset], source_role='U_s',
                 augmentation_seed=SEED+63, inherited_fusion_weights=False,
                 anchor_selection=('user-designated original native real gain' if dataset == 'lora'
                                   else 'original source-only selected R17'))
    base.fit(rt, dataset, initial_anchor_identity=False,
             solver_description='normalized_frequency_context_real_relaxed_two_cg_steps',
             final_correction_capped=False, extra_gradient_layer='relax', native_lora_gain=True,
             pseudo_ce_weight=.2, pseudo_wrong_weight=5., train_all_priors=True, prior_cap=.25,
             train_action=True, clean_teacher_weight=1., train_real=True, action_pair_weight=.1,
             anchor_margin_weight=1., joint_failure_weight=.5, seed=SEED, source_pool=pool,
             fusion_type=SharedScaledFrequencyGain, proof_details=proof)


def dispatch(runtime):
    run_runtime(runtime)
    source_dispatch(runtime, worker_module=MODULE, success_status='SOURCE_FROZEN')


def publish(repo, output, context, ssh_config, lora_gpu, wisig_gpu):
    from experiments.pamf_lora_main.publish import release, release_commit

    saved = read(context)
    rt = {key:saved[key] for key in ('project','python','frozen_sources')}
    project = PurePosixPath(rt['project'])
    releases, runs = project/'releases', project/'runs'
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo),
              release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN),
              gpu_by_dataset={'lora':lora_gpu,'wisig':wisig_gpu},
              external_releases=[str(runs/name) for name in ANCESTORS]+[str(releases/base.REFERENCE)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('dispatch').add_argument('runtime', type=Path)
    row = sub.add_parser('worker')
    row.add_argument('runtime', type=Path)
    row.add_argument('dataset', choices=tuple(SIMULATION))
    entry = sub.add_parser('publish')
    for key in ('repo','output','context','ssh-config'):
        entry.add_argument('--'+key, type=Path, required=True)
    for key in ('lora-gpu','wisig-gpu'):
        entry.add_argument('--'+key, type=int, required=True)
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'publish':publish}[args.pop('command')](**args)


if __name__ == '__main__':
    main()
