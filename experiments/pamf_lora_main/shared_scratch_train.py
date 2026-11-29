"""Train a common random-initialized restorer using source U and frozen teachers."""

import argparse
import importlib
import os
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import (
    DEVICE, LORA_GAIN, WISIG_CACHE, activate_wisig_archive, as_complex,
)
from experiments.pamf_lora_main.shared_dura_realgain_run import REFERENCE, dispatch
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher, teacher_kl
from experiments.pamf_lora_main.shared_scratch_model import ScratchDuraRealGain
from experiments.pamf_lora_main.w24_native_dura import source_pair

RUN = '20261129-phase1-shared-scratch-dura-realgain-s2026112963-r01'
SEED, STEPS = 2026112963, 10000
BATCH = {'lora': 2, 'wisig': 16}


def source_data(rt, dataset):
    """Read only source U IQ and its index; no restoration checkpoint is loaded."""
    from experiments.cric_dura_comparison.bootstrap import activate, numerical_policy
    numerical_policy()
    activate(rt)
    project = Path(rt['project'])
    if dataset == 'lora':
        release = project / 'releases' / f'{LORA_GAIN}-release'
        activate_wisig_archive(release)
        activate_wisig_archive(Path(read(release / 'runtime.json')['w24_release_root']))
        from experiments.pamf_lora_main import w24_joint_pamf as joint
        old = read(project / 'runs' / LORA_GAIN / 'frequency_inphase_native' / 'fit-inputs.json')
        root = Path(old['source_root'])
        contract = joint.source_contract(root)
        source = joint.source_role(root, contract, 'U_s')[0]
        return source, np.arange(len(source))
    if dataset != 'wisig':
        raise ValueError('Expected registered dataset')
    activate_wisig_archive(project / 'releases' / REFERENCE)
    original = importlib.import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
    source, ids, _ = original.core.source_iq(project / 'runs' / WISIG_CACHE / 'cache')
    return source, ids


def objective(model, teacher, clean, observed):
    output = model(observed)
    preserved = model(clean)
    with torch.no_grad():
        logits = teacher(clean)
        confidence, label = logits.softmax(-1).max(-1)
        accepted = confidence >= .95
    output_logits = teacher(output)
    clean_logits = teacher(preserved)
    ce = F.cross_entropy(output_logits, label, reduction='none')
    pseudo = (ce * accepted).sum() / accepted.sum().clamp_min(1)
    wave = (output-clean).abs().square().mean()
    keep = (preserved-clean).abs().square().mean()
    loss = teacher_kl(logits, output_logits) + teacher_kl(logits, clean_logits) + .2*pseudo + .2*wave + 1.5*keep
    return loss, accepted.sum()


def worker(runtime, dataset):
    rt = read(runtime)
    source, ids = source_data(rt, dataset)
    teacher = source_teacher(rt, dataset)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    generator = torch.Generator(device=DEVICE).manual_seed(SEED+1)
    rng = np.random.default_rng(SEED+2)
    model = ScratchDuraRealGain().to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=3e-5)
    started = monotonic()
    accepted_count = 0
    for step in range(1, STEPS+1):
        raw = as_complex(source[rng.choice(ids, BATCH[dataset], replace=False)])
        clean, observed, _, _ = source_pair(raw, generator)
        loss, accepted = objective(model, teacher, clean, observed)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss) or (step == 1 and not bool(norm > 0)):
            raise FloatingPointError('Source smoke requires a finite loss and nonzero gradient')
        if step == 1:
            print('SCRATCH_REAL_CHECKPOINT_TEACHER_SMOKE', dataset, 'PASS', flush=True)
        opt.step()
        scheduler.step()
        accepted_count += int(accepted)
        if step == 1 or step % 50 == 0:
            print('SCRATCH_TRAIN', dataset, step, float(loss.detach()), float(norm), flush=True)
    torch.cuda.synchronize()
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, seed=SEED, steps=STEPS,
                 batch=BATCH[dataset], source_u_count=len(ids), source_u_exposures=STEPS*BATCH[dataset],
                 architecture=model.__class__.__name__,
                 pseudo_accepted=accepted_count, pseudo_confidence=.95,
                 teacher='LoRa W24 E104' if dataset == 'lora' else 'WiSig Tri-SIG-TIME SSL F0 default head',
                 initialization='random_restorer_no_restoration_checkpoint', TX_reads=0, V_reads=0, target_reads=0,
                 parameters=sum(p.numel() for p in model.parameters()), seconds=monotonic()-started,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    folder = Path(rt['run_root']) / dataset
    with (folder / 'model.pt').open('xb') as output:
        torch.save(dict(model=model.state_dict(), proof=proof), output)
    write(folder / 'fit.json', proof)


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {k: source[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN),
              allowed_gpus=[3, 7], external_releases=[str(runs/LORA_GAIN), str(runs/WISIG_CACHE),
                                                      str(releases/REFERENCE)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    dispatch_args = actions.add_parser('dispatch')
    dispatch_args.add_argument('runtime', type=Path)
    worker_args = actions.add_parser('worker')
    worker_args.add_argument('runtime', type=Path)
    worker_args.add_argument('dataset', choices=('lora', 'wisig'))
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'dispatch':
        dispatch(args['runtime'], worker_module=__spec__.name, success_status='SOURCE_FROZEN')
    elif action == 'worker':
        worker(**args)
    else:
        publish(**args)
