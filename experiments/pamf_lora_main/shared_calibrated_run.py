"""Source-only calibration of the common R17/real-gain fusion choices."""
import argparse
import importlib
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, WISIG_CACHE, WISIG_PACKET, WISIG_PARENT, as_complex
from experiments.pamf_lora_main.shared_dura_realgain_run import REFERENCE, dispatch
from experiments.pamf_lora_main import shared_twoprior_run as shared
from experiments.pamf_lora_main.shared_practical_urban_run import practical_pool, source_teacher
from experiments.pamf_lora_main.shared_calibrated_choice import Reliability, SpectrumReliability, choices, choose, features, pseudo_targets, pairwise_loss, physical_features, spectral_features

RUN = '20261129-phase1-shared-calibrated-gain-s2026112957-r01'
PARENT = '20261128-phase1-dura-realgain-crossdata-s2026112845-r02'
SEED, STEPS = 2026112957, 1000
BATCH = {'lora': 2, 'wisig': 16}
TARGET_REQUIRED_FILES = ('fit.json', 'gain.pt')


@torch.no_grad()
def branches(z, r17, gain, dataset):
    scale = z.abs().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    physical, _ = r17(z)
    real = gain(z) if dataset == 'lora' else gain(z / scale) * scale
    return choices(z, physical, real)


def fit(rt, dataset, *, pairwise=False, physical=False, spectral=False):
    source, ids, r17, gain = shared.experts(rt, dataset)
    teacher = source_teacher(rt, dataset)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    if spectral and not physical:
        raise ValueError('Spectral model requires physical features')
    model = (SpectrumReliability() if spectral else Reliability(12 if physical else 8)).to(DEVICE).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=3e-5)
    started = monotonic()
    accepted_total = 0
    smoke_count = min(16, len(ids))

    def objective(clean, observed):
        with torch.no_grad():
            clean_logits = teacher(clean)
            values = branches(observed, r17, gain, dataset)
            logits = torch.stack([teacher(value) for value in values], 1)
            targets, accepted = pseudo_targets(clean_logits, logits)
            x = features(logits)
            if physical:
                x = torch.cat((x, physical_features(values)), -1)
            spectra = spectral_features(values) if spectral else None
        scores = model(x, spectra) if spectral else model(x)
        calibration = (F.binary_cross_entropy_with_logits(scores, targets.float(), reduction='none') * accepted[:, None]).sum() / (4 * accepted.sum()).clamp_min(1)
        loss = pairwise_loss(scores, targets, accepted) + .1 * calibration if pairwise else calibration
        return loss, accepted, scores

    def smoke(clean, observed):
        loss, accepted, _ = objective(as_complex(clean[:smoke_count]), as_complex(observed[:smoke_count]))
        grad, = torch.autograd.grad(loss, model.net[-1].weight)
        if not accepted.any() or not torch.isfinite(grad).all() or not bool(grad.norm() > 0):
            raise ValueError('Source real-checkpoint smoke needs accepted pseudo-labels and finite nonzero gradient')
        print('SHARED_CALIBRATED_REAL_CHECKPOINT_SMOKE', dataset, smoke_count, 'PASS', flush=True)

    clean_pool, obs_pool, counts = practical_pool(source, ids, dataset, smoke)
    for step in range(1, STEPS + 1):
        index = rng.choice(len(clean_pool), BATCH[dataset], replace=False)
        loss, accepted, _ = objective(as_complex(clean_pool[index]), as_complex(obs_pool[index]))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite source-only reliability objective')
        optimizer.step()
        schedule.step()
        accepted_total += int(accepted.sum())
        if step == 1 or step % 50 == 0:
            print('SHARED_CALIBRATED_FIT', dataset, step, float(loss.detach()), accepted_total, flush=True)
    torch.cuda.synchronize()
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, seed=SEED, updates=STEPS, batch=BATCH[dataset],
                 U_pool=len(ids), simulation_pool=4096, simulation_scenes=counts, simulation_seed=SEED+61,
                 U_exposures=STEPS*BATCH[dataset], pseudo_accepted=accepted_total, pseudo_threshold=.95,
                 F_reads=5*(STEPS*BATCH[dataset]+smoke_count), TX_reads=0, V_reads=0, target_reads=0,
                 teacher='LoRa W24 E104' if dataset == 'lora' else 'WiSig Tri-SIG-TIME SSL F0 default head',
                 parameters=sum(p.numel() for p in model.parameters()), seconds=monotonic()-started,
                 objective='pairwise_correct_vs_wrong_plus_0.1_calibration' if pairwise else 'per_branch_calibration',
                 physical_features=physical,
                 spectral_features=spectral,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated(), branch_order=['input','r17','real_gain','aligned_half_fusion'])
    folder = Path(rt['run_root']) / dataset
    with (folder/'gain.pt').open('xb') as out:
        torch.save(dict(weights=model.state_dict(), proof=proof), out)
    write(folder/'fit.json', proof)


def bind_target(rt, dataset):
    from experiments.pamf_restoration.models import complex_iq, pair
    source, ids, r17, gain = shared.experts(rt, dataset)
    teacher = source_teacher(rt, dataset)
    project = Path(rt['project'])
    folder = project/'runs'/RUN/dataset
    proof = read(folder/'fit.json')
    frozen = torch.load(folder/'gain.pt', map_location=DEVICE, weights_only=True)
    if (frozen['proof'] != proof or proof['status'] != 'SOURCE_FROZEN' or
            (proof['dataset'], proof['seed'], proof['updates']) != (dataset, SEED, STEPS) or
            any(proof[k] for k in ('TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected the preregistered source-only frozen reliability model')
    physical = bool(proof.get('physical_features', False))
    spectral = bool(proof.get('spectral_features', False))
    model = (SpectrumReliability() if spectral else Reliability(12 if physical else 8)).to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(frozen['weights'], strict=True)
    if dataset == 'lora':
        from experiments.pamf_lora_main.lora_r69_w24_source_control import boot, restore_packets
        _, _, _, _, gate, dura_model = boot(rt)

        def dura(z):
            cpu = np.asarray(z.detach().contiguous().view(torch.float32).tolist(), dtype=np.float32).view(np.complex64)
            restored, _ = restore_packets(cpu, gate, dura_model)
            return as_complex(restored)
    else:
        module = importlib.import_module('experiments.pamf_unrolled_restore.wisig_short_training_source')
        engine = module.original_r69(project/'runs'/WISIG_PARENT)

        def dura(z):
            recovered, = engine(pair(z))
            return complex_iq(recovered)

    @torch.no_grad()
    def decisions(raw):
        z = as_complex(raw)
        values = branches(z, r17, gain, dataset)
        logits = torch.stack([teacher(value) for value in values], 1)
        x = features(logits)
        if physical:
            x = torch.cat((x, physical_features(values)), -1)
        scores = model(x, spectral_features(values)) if spectral else model(x)
        selected = choose(values, scores)
        signals = (z, values[1], values[2], dura(z), selected)
        output = [np.asarray(teacher(value).argmax(1).detach().cpu().tolist(), dtype=np.int16) for value in signals]
        if any(row.shape != (len(z),) for row in output):
            raise ValueError('Invalid frozen default-head output')
        return np.stack(output)
    return source, ids, decisions


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {k: source[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN),
              lora_frozen_root=str(runs/PARENT), allowed_gpus=[0, 7],
              external_releases=[str(runs/n) for n in (LORA_ACTION, LORA_GAIN, WISIG_CACHE, WISIG_PACKET,
                  WISIG_PARENT, PARENT, '20261128-diagnostic-lora-r69-full-w24-s2026112895-r01')]+[str(releases/REFERENCE)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'worker'):
        child = commands.add_parser(action)
        child.add_argument('runtime', type=Path)
        if action == 'worker':
            child.add_argument('dataset', choices=('lora', 'wisig'))
    pub = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'dispatch':
        dispatch(args['runtime'], worker_module=__spec__.name, success_status='SOURCE_FROZEN')
    elif action == 'worker':
        fit(read(args['runtime']), args['dataset'])
    else:
        publish(**args)
