"""Train LoRa packet-only physical mixing using authorized E104 supervision."""

import argparse
from pathlib import Path, PurePosixPath
import os
import subprocess
import sys
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_lora_physical_distill as base
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, as_complex
from experiments.pamf_lora_main.dura_real_gain_amplitude import R17AmplitudeGain
from experiments.pamf_lora_main.dura_real_gain_physical_gate import PhysicalPacketGate
from experiments.pamf_lora_main.dura_real_gain_unroll import fused_anchor_unroll
from experiments.pamf_restoration.models import pair

RUN = '20261128-phase1-lora-physical-gate-s2026113233-r01'
PARENT = '20261128-phase1-lora-r07-physical-distill-s2026113185-r01'
SEED, STEPS, ROLE_BATCH = 2026113233, 1500, 5


def fit(rt):
    joint, native, old, contract, reader, tracker, baseline, r17 = base.boot(rt)
    source = Path(old['source_root'])
    parent_root = Path(rt['project'])/'runs'/PARENT
    parent = torch.load(parent_root/'gain.pt', map_location=DEVICE, weights_only=True)
    proof = read(parent_root/'fit.json')
    if (parent['proof'] != proof or (proof['status'], proof['seed'], proof['updates']) !=
            ('SOURCE_FROZEN', 2026113185, 1500) or not proof['F_frozen'] or
            any(proof[k] for k in ('U_truth_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected lawful same-contract LoRa physical parent')
    r17.estimator.load_state_dict(parent['estimator'], strict=True)
    r17.eval().requires_grad_(False)
    gain = R17AmplitudeGain(1024).to(DEVICE).eval().requires_grad_(False)
    gain.load_state_dict(parent['weights'], strict=True)
    started_preparation = monotonic()
    clean_source, observed_source, labels, receivers = base.source_training_pairs(joint, source, contract, Path(rt['run_root']))
    preparation_seconds = monotonic()-started_preparation
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    gate = PhysicalPacketGate().to(DEVICE).train()
    optimizer = torch.optim.AdamW(gate.parameters(), lr=1e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=1e-6)
    accepted, started = 0, monotonic()
    for step in range(1, STEPS+1):
        li = np.asarray([rng.choice(np.flatnonzero(receivers[:500] == rx)) for rx in joint.SOURCE])
        ui = np.asarray([rng.choice(np.flatnonzero(receivers[500:] == rx)) for rx in joint.SOURCE])
        indices = np.concatenate((li, 500+ui))
        clean, observed = base.normalize_pair(as_complex(clean_source[indices]), as_complex(observed_source[indices]))
        with torch.no_grad():
            p, _ = baseline(observed)
            pc, _ = baseline(clean)
            candidate = fused_anchor_unroll(r17, gain, observed, p)
            candidate_clean = fused_anchor_unroll(r17, gain, clean, pc)
            _, action, _ = r17.estimate(pair(observed))
            _, action_clean, _ = r17.estimate(pair(clean))
            clean_ap, _ = joint.normalize_aperture(tracker.aperture(clean))
            confidence, pseudo = reader(clean_ap)[0][ROLE_BATCH:].softmax(-1).max(-1)
            active_u = confidence >= .95
            base_ap, _ = joint.normalize_aperture(tracker.aperture(p))
            base_logits = reader(base_ap)[0]
            clean_base_ap, _ = joint.normalize_aperture(tracker.aperture(pc))
            clean_base_logits = reader(clean_base_ap)[0]
        output, weight = gate(observed, p, candidate, action)
        preserved, _ = gate(clean, pc, candidate_clean, action_clean)
        aperture, _ = joint.normalize_aperture(tracker.aperture(output))
        logits = reader(aperture)[0]
        preserved_ap, _ = joint.normalize_aperture(tracker.aperture(preserved))
        preserved_logits = reader(preserved_ap)[0]
        targets = torch.cat((torch.as_tensor(labels[li], device=DEVICE, dtype=torch.long), pseudo))
        active = torch.cat((torch.ones(ROLE_BATCH, device=DEVICE, dtype=torch.bool), active_u))
        recognition = base.recognition_retention(logits, base_logits, targets, active)
        clean_kl = F.kl_div(F.log_softmax(preserved_logits, -1), F.softmax(clean_base_logits, -1), reduction='batchmean')
        loss = recognition + 2.*clean_kl + .5*(output-p).abs().square().mean() + .1*(weight-.5).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if step == 1:
            grad = gate.net[-1].weight.grad
            if not torch.isfinite(grad).all() or not bool(grad.norm() > 0):
                raise ValueError('Physical gate must have finite nonzero gradient')
        norm = torch.nn.utils.clip_grad_norm_(gate.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite source loss')
        optimizer.step()
        schedule.step()
        accepted += int(active_u.sum())
        if step == 1 or step % 50 == 0:
            print('LORA_PHYSICAL_GATE_FIT', step, float(loss.detach()), float(norm), flush=True)
    torch.cuda.synchronize()
    result = dict(status='SOURCE_FROZEN', dataset='lora', seed=SEED, updates=STEPS,
                  labeled_exposures=STEPS*ROLE_BATCH, unlabeled_exposures=STEPS*ROLE_BATCH,
                  accepted_pseudolabels=accepted, pseudo_threshold=.95, F_frozen=True,
                  U_truth_reads=0, V_reads=0, target_reads=0, parent=PARENT,
                  source_L_pool=500, source_U_pool=500, fixed_R02_R07_R17_gain=True,
                  preparation_seconds=preparation_seconds, parameters=sum(x.numel() for x in gate.parameters()),
                  seconds=monotonic()-started, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    root = Path(rt['run_root'])
    with (root/'gate.pt').open('xb') as stream:
        torch.save(dict(weights=gate.state_dict(), proof=result), stream)
    write(root/'fit.json', result)


def dispatch(runtime):
    rt = read(runtime)
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        lines = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'], text=True).splitlines()
        available = [gpu for gpu, free in (tuple(int(x.strip()) for x in line.split(',')) for line in lines) if free >= 12288]
        gpu = next(x for x in (5,7,2,3,6,1,4,0) if x in available)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
        with (root/'fit.log').open('x', encoding='utf-8') as log:
            proc = subprocess.Popen([sys.executable,'-u','-m',__spec__.name,'fit',str(runtime)],
                                    env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        write(root/'state.json',dict(status='FIT',pid=proc.pid,gpu=gpu),exclusive=False)
        if proc.wait():
            raise RuntimeError('Source fit failed; preserve partial outputs')
        write(root/'state.json',dict(status='SOURCE_FROZEN',gpu=gpu),exclusive=False)
    except Exception as error:
        write(root/'state.json',dict(status='FAILED',error=str(error)),exclusive=False)
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    rt0 = read(context)
    rt = {key: rt0[key] for key in ('project','python','frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    rt.update(run_id=RUN,runner=__spec__.name,code_commit=release_commit(repo),
              release_root=str(releases/f'{RUN}-release'),run_root=str(runs/RUN),
              external_releases=[str(runs/x) for x in (PARENT,LORA_ACTION,LORA_GAIN)] +
              [str(releases/f'{LORA_GAIN}-release')])
    release(repo,output,rt,ssh_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action',required=True)
    for action in ('dispatch','fit'):
        commands.add_parser(action).add_argument('runtime',type=Path)
    pub=commands.add_parser('publish')
    for field in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+field,type=Path,required=True)
    args=vars(parser.parse_args())
    action=args.pop('action')
    if action=='publish':
        publish(**args)
    elif action=='dispatch':
        dispatch(args['runtime'])
    else:
        fit(read(args['runtime']))
