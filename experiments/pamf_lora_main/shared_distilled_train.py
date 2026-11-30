"""Source-only expert and classifier distillation into a shared scratch restorer."""
import argparse
import importlib
from pathlib import Path, PurePosixPath
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_scratch_train as base
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, as_complex, lora_models
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher, teacher_kl
from experiments.pamf_lora_main.shared_scratch_relaxed_model import ScratchRelaxedDuraRealGain
from experiments.pamf_lora_main.w24_native_dura import source_pair
from experiments.pamf_restoration.models import complex_iq, pair

RUN = '20261129-phase1-shared-distill-relaxed-s2026112979-r01'
SEED, STEPS = 2026112979, 10000
R69_RUN = '20261021-phase1-restoration-R65-four-route-s2026092701-m4-r69'
R69_RELEASE = 'pamf_stage2_inference_20261021_r01'


def restoration_teacher_name(dataset):
    return 'LoRa native real gain' if dataset == 'lora' else 'WiSig fixed DURA v1'


def margin_retention(clean_logits, expert_logits, student_logits):
    """Keep an expert margin only when it agrees with a confident clean pseudo-label."""
    clean_logits, expert_logits = clean_logits.detach(), expert_logits.detach()
    confidence, label = clean_logits.softmax(-1).max(-1)
    eligible = (confidence >= .95) & (expert_logits.argmax(-1) == label)
    index = label[:, None]
    mask = F.one_hot(label, num_classes=student_logits.shape[-1]).bool()
    expert_margin = expert_logits.gather(1, index).squeeze(1) - expert_logits.masked_fill(mask, -torch.inf).max(-1).values
    student_margin = student_logits.gather(1, index).squeeze(1) - student_logits.masked_fill(mask, -torch.inf).max(-1).values
    penalty = F.relu(expert_margin - student_margin)
    accepted = eligible.sum()
    return (penalty * eligible).sum() / accepted.clamp_min(1), accepted


def load_expert(rt, dataset):
    project = Path(rt['project'])
    if dataset == 'lora':
        _, _, expert = lora_models(project)
        return lambda signal: expert(signal)[0]
    if dataset != 'wisig':
        raise ValueError('Expected registered dataset')
    release = project / 'releases' / R69_RELEASE
    if not release.is_dir():
        raise ValueError('Fixed DURA v1 runtime release missing')
    package = importlib.import_module('experiments')
    package.__path__ = [str(release / 'experiments'), *package.__path__]
    engine = importlib.import_module('experiments.pamf_stage2_inference.engine')
    runtime = importlib.import_module('experiments.pamf_stage2_inference.runtime')
    if not Path(engine.__file__).resolve().is_relative_to(release.resolve()):
        raise ValueError('Expected archived fixed DURA v1 engine')
    model, payload = runtime.load_model(SimpleNamespace(parent_run=project / 'runs' / R69_RUN), DEVICE)
    if payload.get('data_contract') != 'original7/63/30':
        raise ValueError('DURA v1 source contract mismatch')
    expert = engine.InferenceEngine(model, reader=None, reuse=True, graph=True, native=False)
    return lambda signal: complex_iq(expert(pair(signal))[0].clone())


def setup_training(rt, dataset):
    from experiments.cric_dura_comparison.bootstrap import activate, numerical_policy
    numerical_policy()
    activate(rt)
    # WiSig's source archive also supplies inference modules. Select the fixed
    # DURA archive before importing that source helper, so its package is cached.
    expert = load_expert(rt, dataset) if dataset == 'wisig' else None
    source, ids = base.source_data(rt, dataset)
    if expert is None:
        expert = load_expert(rt, dataset)
    teacher = source_teacher(rt, dataset)
    return source, ids, expert, teacher


def forward_pair(module, first, second, batch_pair):
    if batch_pair:
        return module(torch.cat((first, second), dim=0)).chunk(2, dim=0)
    return module(first), module(second)


def objective(model, expert, teacher, clean, observed, *, batch_pair=False):
    with torch.no_grad():
        reference = expert(observed).detach()
        clean_logits, expert_logits = forward_pair(teacher, clean, reference, batch_pair)
        confidence, label = clean_logits.softmax(-1).max(-1)
        mask = confidence >= .95
    output, preserved = forward_pair(model, observed, clean, batch_pair)
    logits, preserved_logits = forward_pair(teacher, output, preserved, batch_pair)
    accepted = mask.sum()
    pseudo = (F.cross_entropy(logits, label, reduction='none') * mask).sum() / accepted.clamp_min(1)
    margin, kept = margin_retention(clean_logits, expert_logits, logits)
    power = clean.abs().square().mean(-1).clamp_min(1e-8)
    imitation = ((output-reference).abs().square().mean(-1) / power).mean()
    loss = (teacher_kl(clean_logits, logits) + teacher_kl(clean_logits, preserved_logits)
            + .5 * teacher_kl(expert_logits, logits) + .2 * pseudo + margin + imitation
            + .2 * (output-clean).abs().square().mean() + 1.5 * (preserved-clean).abs().square().mean())
    return loss, accepted, kept


def worker(runtime, dataset):
    rt = read(runtime)
    batch_pair = dataset in rt.get('distillation_batched_datasets', ())
    source, ids, expert, teacher = setup_training(rt, dataset)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    generator = torch.Generator(device=DEVICE).manual_seed(SEED + 1)
    rng = np.random.default_rng(SEED + 2)
    model = ScratchRelaxedDuraRealGain().to(DEVICE).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=3e-5)
    accepted = torch.zeros((), device=DEVICE, dtype=torch.int64)
    retained = torch.zeros_like(accepted)
    started = monotonic()
    for step in range(1, STEPS + 1):
        raw = as_complex(source[rng.choice(ids, base.BATCH[dataset], replace=False)])
        clean, observed, _, _ = source_pair(raw, generator)
        loss, pseudo_count, kept = objective(model, expert, teacher, clean, observed, batch_pair=batch_pair)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss) or (step == 1 and not bool(norm > 0)):
            raise FloatingPointError('Source smoke requires a finite loss and nonzero gradient')
        if step == 1:
            print('DISTILL_REAL_CHECKPOINT_SOURCE_SMOKE', dataset, 'PASS', flush=True)
        optimizer.step()
        schedule.step()
        accepted += pseudo_count
        retained += kept
        if step == 1 or step % 50 == 0:
            print('DISTILL_TRAIN', dataset, step, float(loss.detach()), float(norm), flush=True)
    torch.cuda.synchronize()
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, seed=SEED, steps=STEPS,
                 batch=base.BATCH[dataset], source_u_count=len(ids), source_u_exposures=STEPS*base.BATCH[dataset],
                 architecture=model.__class__.__name__, pseudo_accepted=int(accepted), margin_accepted=int(retained),
                 paired_training_forward=batch_pair,
                 pseudo_confidence=.95, teacher='LoRa W24 E104' if dataset == 'lora' else 'WiSig Tri-SIG-TIME SSL F0 default head',
                 restoration_teacher=restoration_teacher_name(dataset),
                 initialization='random_restorer_no_restoration_checkpoint', TX_reads=0, V_reads=0, target_reads=0,
                 parameters=sum(p.numel() for p in model.parameters()), seconds=monotonic()-started,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    folder = Path(rt['run_root']) / dataset
    with (folder / 'model.pt').open('xb') as stream:
        torch.save(dict(model=model.state_dict(), proof=proof), stream)
    write(folder / 'fit.json', proof)


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases / f'{RUN}-release'), run_root=str(runs / RUN), allowed_gpus=[0, 5],
              external_releases=[str(runs/base.LORA_GAIN), str(runs/LORA_ACTION), str(runs/base.WISIG_CACHE),
                                 str(releases/base.REFERENCE), str(runs/R69_RUN), str(releases/R69_RELEASE)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for phase in ('dispatch', 'worker'):
        child = actions.add_parser(phase)
        child.add_argument('runtime', type=Path)
        if phase == 'worker':
            child.add_argument('dataset', choices=('lora', 'wisig'))
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'dispatch':
        base.dispatch(args['runtime'], worker_module=__spec__.name, success_status='SOURCE_FROZEN')
    elif action == 'worker':
        worker(**args)
    else:
        publish(**args)
