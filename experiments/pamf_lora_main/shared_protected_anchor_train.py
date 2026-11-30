"""Train the protected-anchor restorer on legal source U with frozen teachers."""

import argparse
from itertools import chain
import os
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_distilled_train as training
from experiments.pamf_lora_main import shared_scratch_train as source
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, WISIG_PARENT, as_complex
from experiments.pamf_lora_main.shared_practical_urban_run import teacher_kl
from experiments.pamf_lora_main.shared_protected_anchor_model import RADIUS, SharedProtectedAnchorDura
from experiments.pamf_lora_main.shared_retrain_pair import train_scope
from experiments.pamf_lora_main.w24_native_dura import source_pair


RUN = '20261130-phase1-shared-protected-anchor-train-s2026112979-r01'
MODULE = 'experiments.pamf_lora_main.shared_protected_anchor_train'
SEED, SIM_SEED, DATA_SEED = 2026112979, 2026112980, 2026112981
STEPS = 10000
BATCH = {'lora': 2, 'wisig': 16}
STAGES = ('map1', 'map2', 'map3')
TEACHERS = {
    'lora': ('LoRa W24 E104', 'LoRa native real gain'),
    'wisig': ('WiSig Tri-SIG-TIME SSL F0 default head', 'WiSig source-selected R17'),
}
CONFIDENCE = .95
LR, WEIGHT_DECAY, ETA_MIN = 3e-4, 1e-4, 3e-5
ANCHOR_WEIGHTS = dict(clean_kl=1., clean_head_kl=1., expert_kl=.5, pseudo_ce=.2,
                      expert_margin=1., expert_nmse=1., clean_mse=.2, identity_mse=1.5)
STAGE_WEIGHTS = dict(expert_nmse=1., clean_kl=1., anchor_margin=1., identity_mse=1.5)
FINAL_CLEAN_HEAD_WEIGHT = 1.
CLIP_NORM = 1.


def normalized_mse(output, reference, clean_power):
    return ((output-reference).abs().square().mean(-1) / clean_power).mean()


def objective(model, expert, teacher, clean, observed):
    """Return the independent anchor and averaged solver losses and source counts."""
    with torch.no_grad():
        reference = expert(observed)
        clean_logits, expert_logits = teacher(clean), teacher(reference)
        confidence, label = clean_logits.softmax(-1).max(-1)
        eligible = confidence >= CONFIDENCE
        clean_power = clean.abs().square().mean(-1).clamp_min(1e-8)

    trajectory = model(observed, return_trajectory=True)
    preserved = model(clean, return_trajectory=True)
    anchor, clean_anchor = trajectory['anchor'], preserved['anchor']
    anchor_logits = teacher(anchor)
    anchor_ce = (F.cross_entropy(anchor_logits, label, reduction='none') * eligible).sum() / eligible.sum().clamp_min(1)
    expert_margin, _ = training.margin_retention(clean_logits, expert_logits, anchor_logits)
    anchor_terms = dict(clean_kl=teacher_kl(clean_logits, anchor_logits),
                        clean_head_kl=teacher_kl(clean_logits, teacher(clean_anchor)),
                        expert_kl=teacher_kl(expert_logits, anchor_logits), pseudo_ce=anchor_ce,
                        expert_margin=expert_margin, expert_nmse=normalized_mse(anchor, reference, clean_power),
                        clean_mse=(anchor-clean).abs().square().mean(),
                        identity_mse=(clean_anchor-clean).abs().square().mean())
    anchor_loss = sum(ANCHOR_WEIGHTS[key] * term for key, term in anchor_terms.items())

    anchor_reference_logits = anchor_logits.detach()
    retained = int((eligible & (anchor_reference_logits.argmax(-1) == label)).sum())
    stage_losses = []
    for stage in STAGES:
        output = trajectory[stage]
        logits = teacher(output)
        anchor_margin, _ = training.margin_retention(clean_logits, anchor_reference_logits, logits)
        stage_terms = dict(expert_nmse=normalized_mse(output, reference, clean_power),
                           clean_kl=teacher_kl(clean_logits, logits), anchor_margin=anchor_margin,
                           identity_mse=(preserved[stage]-clean).abs().square().mean())
        stage_losses.append(sum(STAGE_WEIGHTS[key] * term for key, term in stage_terms.items()))
    solver_loss = torch.stack(stage_losses).mean()
    solver_loss = solver_loss + FINAL_CLEAN_HEAD_WEIGHT * teacher_kl(clean_logits, teacher(preserved['final']))
    return anchor_loss, solver_loss, int(eligible.sum()), retained


def clip_path_gradients(anchor_parameters, solver_parameters):
    return (torch.nn.utils.clip_grad_norm_(anchor_parameters, CLIP_NORM, error_if_nonfinite=True),
            torch.nn.utils.clip_grad_norm_(solver_parameters, CLIP_NORM, error_if_nonfinite=True))


def fixed_proof(dataset):
    classifier, expert = TEACHERS[dataset]
    return dict(status='SOURCE_FROZEN', run_id=RUN, dataset=dataset, seed=SEED,
                simulation_seed=SIM_SEED, data_seed=DATA_SEED, steps=STEPS, batch=BATCH[dataset],
                source_role='U_s', source_u_exposures=STEPS*BATCH[dataset],
                architecture=SharedProtectedAnchorDura.__name__, radius=RADIUS,
                anchor_loss_weights=ANCHOR_WEIGHTS, stage_loss_weights=STAGE_WEIGHTS,
                stage_loss_reduction='mean_over_map1_map2_map3', final_clean_head_kl_weight=FINAL_CLEAN_HEAD_WEIGHT,
                teacher=classifier, restoration_teacher=expert, classifier_forwards_per_step=8,
                pseudo_confidence=CONFIDENCE, optimizer='AdamW', lr=LR, weight_decay=WEIGHT_DECAY,
                gradient_clip_norm=CLIP_NORM, gradient_clip_paths='anchor_and_solver_separate',
                cosine_eta_min=ETA_MIN, checkpoint_selection='fixed_terminal_step',
                initialization='random_restorer_no_restoration_checkpoint', TX_reads=0, V_reads=0, target_reads=0)


def load_frozen(project, dataset, *, device=DEVICE):
    """Load the fixed final weights after both source-only workers have frozen."""
    root = Path(project)/'runs'/RUN
    if read(root/'state.json').get('status') != 'SOURCE_FROZEN':
        raise ValueError('Both registered source training rows must be frozen')
    folder = root/dataset
    proof = read(folder/'fit.json')
    if any(proof.get(key) != value for key, value in fixed_proof(dataset).items()):
        raise ValueError('Frozen weight proof does not match the registered source-only recipe')
    checkpoint = torch.load(folder/'model.pt', map_location=device, weights_only=True)
    if checkpoint['proof'] != proof:
        raise ValueError('Frozen checkpoint and fit proof differ')
    model = SharedProtectedAnchorDura().to(device).eval().requires_grad_(False)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model


def read_runtime(runtime):
    rt = read(runtime)
    gpus = rt.get('allowed_gpus', ())
    if (rt.get('run_id') != RUN or Path(rt['run_root']) != Path(rt['project'])/'runs'/RUN or
            len(gpus) != 2 or any(type(gpu) is not int or gpu < 0 for gpu in gpus) or gpus[0] == gpus[1]):
        raise ValueError('Expected the registered source-only run and two distinct physical GPUs')
    return rt


def worker(runtime, dataset):
    rt = read_runtime(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') not in {str(gpu) for gpu in rt['allowed_gpus']}:
        raise ValueError('Expected a registered physical GPU for this worker')
    with train_scope('innovation'):
        source_iq, ids, expert, teacher = training.setup_training(rt, dataset)

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    generator = torch.Generator(device=DEVICE).manual_seed(SIM_SEED)
    rng = np.random.default_rng(DATA_SEED)
    model = SharedProtectedAnchorDura().to(DEVICE).train()
    anchor_parameters = tuple(chain(model.coarse.parameters(), model.phase_tracker.parameters(), model.gain.parameters()))
    solver_parameters = tuple(chain(model.estimator.parameters(), model.priors.parameters()))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=ETA_MIN)
    accepted = retained = 0
    started = monotonic()
    for step in range(1, STEPS + 1):
        raw = as_complex(source_iq[rng.choice(ids, BATCH[dataset], replace=False)])
        clean, observed, _, _ = source_pair(raw, generator)
        anchor_loss, solver_loss, pseudo, margin = objective(model, expert, teacher, clean, observed)
        loss = anchor_loss + solver_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        anchor_norm, solver_norm = clip_path_gradients(anchor_parameters, solver_parameters)
        if not torch.isfinite(loss) or (step == 1 and (not bool(anchor_norm > 0) or not bool(solver_norm > 0))):
            raise FloatingPointError('Source smoke requires a finite loss and nonzero gradients in both paths')
        if step == 1:
            print('PROTECTED_ANCHOR_REAL_CHECKPOINT_SOURCE_SMOKE', dataset, 'PASS', flush=True)
        optimizer.step()
        schedule.step()
        accepted += pseudo
        retained += margin
        if step == 1 or step % 50 == 0:
            print('PROTECTED_ANCHOR_TRAIN', dataset, step, float(anchor_loss.detach()), float(solver_loss.detach()),
                  float(anchor_norm), float(solver_norm), flush=True)

    torch.cuda.synchronize()
    proof = dict(fixed_proof(dataset), source_u_count=len(ids), pseudo_accepted=accepted, margin_accepted=retained,
                 parameters=sum(p.numel() for p in model.parameters()), seconds=monotonic()-started,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    folder = Path(rt['run_root'])/dataset
    with (folder/'model.pt').open('xb') as stream:
        torch.save(dict(model=model.state_dict(), proof=proof), stream)
    write(folder/'fit.json', proof)


def dispatch(runtime):
    read_runtime(runtime)
    source.dispatch(runtime, worker_module=MODULE, success_status='SOURCE_FROZEN')


def publish(repo, output, context, ssh_config, gpus):
    from experiments.pamf_lora_main.publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo), allowed_gpus=gpus,
              release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN),
              external_releases=[str(runs/name) for name in (source.LORA_GAIN, LORA_ACTION, source.WISIG_CACHE,
                                                              WISIG_PARENT)] + [str(releases/source.REFERENCE)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('dispatch').add_argument('runtime', type=Path)
    child = commands.add_parser('worker')
    child.add_argument('runtime', type=Path)
    child.add_argument('dataset', choices=tuple(BATCH))
    pub = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    pub.add_argument('--gpus', type=int, nargs=2, required=True)
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[args.pop('action')](**args)


if __name__ == '__main__':
    main()
