"""Fit the shared coupled-frequency DURA solve and screen the fixed Practical panels."""

import argparse
from functools import partial
from pathlib import Path
from time import monotonic

import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_action_crossfit_run as prior
from experiments.pamf_lora_main.dura_real_gain_coupled_solve import (
    BANDS, CG_STEPS, MAX_GAIN, PAIR_WEIGHT, PHASE_WEIGHT, STAGES, CoupledSolveRecovery,
    Observation, training_loss,
)
from experiments.pamf_lora_main.dura_real_gain_lifted_detail import ROUTING
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_restoration.models import pair


base, detail, source = prior.base, prior.details, prior.source
RUNS = {'lora': '20261202-phase1-lora-r17-coupled-solve-s2026121121-r01',
        'wisig': '20261202-phase1-wisig-r17-coupled-solve-s2026121129-r01'}
SEEDS = {'lora': 2026121121, 'wisig': 2026121129}
GPUS = prior.GPUS
MINIMUM_FREE_MIB = {'lora': 10240, 'wisig': 6144}
BLOCK, VIEWS, EPOCHS = prior.BLOCK, prior.VIEWS, prior.EPOCHS
POLICY, COUNTS, RECEIVERS = prior.POLICY, prior.COUNTS, prior.RECEIVERS
EXTRAS = (('diagonal_solve', 'refit_local_'),)


def expected(dataset):
    return dict(detail.expected(dataset), method='conjugate_frequency_pcg_dual_stage', seed=SEEDS[dataset],
                initialization='fresh_real_spectral_prior_and_clean_detail', practical_bands=BANDS,
                practical_prior_gain_limit=MAX_GAIN, practical_phase_weight=PHASE_WEIGHT,
                practical_pair_weight=PAIR_WEIGHT, practical_stages=STAGES, cg_per_stage=CG_STEPS,
                preconditioner='two_by_two_positive_block_average_main_image',
                comparative_readout='same_weight_diagonal_normal', source_observation_storage='host')


@torch.no_grad()
def prepare(model, waves, batch, dataset):
    clean, left, right = waves
    cache = None
    for i in range(0, len(clean), batch):
        j = min(i+batch, len(clean))
        raw = torch.cat((left[i:j], right[i:j], clean[i:j])).to(base.DEVICE)
        observed = model.packet_observation(raw)
        if not all(bool(value.isfinite().all()) for value in observed) or bool((observed.sigma <= 0).any()):
            raise FloatingPointError('Illegal cached source waveform or nonpositive R07 variance')
        if cache is None:
            cache = Observation(*(torch.empty((3, len(clean), *x.shape[1:]), dtype=x.dtype)
                                  for x in observed))
        for target, values in zip(cache, observed, strict=True):
            target[:, i:j].copy_(values.unflatten(0, (3, j-i)))
        if i == 0 or j % 960 == 0 or j == len(clean):
            print('COUPLED_SOURCE_OBSERVATIONS', dataset, j, len(clean), flush=True)
    return cache, clean


@torch.no_grad()
def calibrate(model, bank, per_session):
    left, right, clean = bank.severity
    limit = torch.quantile(clean.reshape(-1, per_session), .99, dim=1).max()
    practical = torch.cat((left, right)).median()
    width = (practical-limit).clamp_min(.3)
    model.clean_limit.copy_(limit)
    model.width.copy_(width)
    return dict(source_clean_severity_limit=float(limit), source_severity_width=float(width),
                source_practical_severity_median=float(practical))


@torch.no_grad()
def verify_real_observation(model, original, raw, dataset):
    args = model.observation(raw)
    native_action = args[4]
    recast = Action(native_action.kernel, native_action.main, native_action.image)
    observation = args[1]
    torch.testing.assert_close(recast(observation), native_action(observation), rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(recast.adjoint(observation), native_action.adjoint(observation), rtol=1e-6, atol=1e-7)
    _, local, r17, _ = base.native_parts(original, raw, dataset)
    output, diagonal, anchor, dose = model.recover(raw)
    torch.testing.assert_close(anchor, local if dataset == 'lora' else r17, rtol=3e-4, atol=1e-5)
    if not all(bool(x.isfinite().all()) for x in (output, diagonal, anchor, dose)):
        raise FloatingPointError('Real checkpoint produced a nonfinite native solve')
    provided = raw if dataset == 'lora' else pair(raw)
    torch.testing.assert_close(model(provided), output if dataset == 'lora' else pair(output), rtol=0, atol=0)


def fit(rt, *, smoke, architecture=CoupledSolveRecovery, contract=expected, objective=training_loss,
        practical_probe=None, train_detail=True, prior_parameter_groups=None, objective_factory=None,
        pair_loader=None):
    numerical_policy()
    dataset, root = rt['dataset'], Path(rt['run_root'])
    proof = contract(dataset)
    seed, start = proof['seed'], monotonic()
    torch.manual_seed(seed)
    archive, source_iq, ids, original, _ = base.bind_source(rt, teacher_factory=lambda *args: None)
    per = proof['source_per_session']
    if pair_loader is None:
        _, waves, _, _ = source.fingerprint.checked_pair_cache(rt, ids, proof)
        if smoke:
            waves = tuple(x[::per][:3] for x in waves)
    else:
        waves = pair_loader(rt, archive, source_iq, ids, proof, smoke=smoke)
    if objective_factory is not None:
        objective = objective_factory(rt, waves, smoke=smoke)
    batch = min(proof['fit_batch'], len(waves[0]))
    model = architecture(original, proof['source_anchor']).to(base.DEVICE).eval()
    bank, clean = prepare(model, waves, batch, dataset)
    proof.update(calibrate(model, bank, 1 if smoke else per))
    if smoke:
        verify_real_observation(model, original, waves[1].to(base.DEVICE), dataset)
    groups = ([dict(params=list(model.real_prior.parameters()), lr=7e-4)]
              if prior_parameter_groups is None else prior_parameter_groups(model))
    if train_detail:
        groups.insert(0, dict(params=list(model.detail.parameters()), lr=6e-4))
    optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
    trainables = [p for group in groups for p in group['params']]
    rng = torch.Generator().manual_seed(seed)
    prepared = monotonic()
    history, updates = [], 0
    epochs = 1 if smoke else proof['epochs']
    for epoch in range(epochs):
        total = torch.zeros(2, device=base.DEVICE)
        schedule = torch.randperm(len(clean), generator=rng).split(batch)
        for rows in schedule:
            sample = Observation(*(x.index_select(1, rows).flatten(0, 1).to(base.DEVICE) for x in bank))
            target = clean.index_select(0, rows).to(base.DEVICE)
            losses = torch.stack(objective(model, sample, target))
            optimizer.zero_grad(set_to_none=True)
            losses.sum().backward()
            if updates == 0:
                heads = ((model.real_prior.network[-1].weight,) if practical_probe is None else practical_probe(model))
                if train_detail:
                    heads = (*heads, model.detail.heads[0].weight)
                if any(p.grad is None or not bool(p.grad.isfinite().all() and p.grad.abs().sum() > 0)
                       for p in heads):
                    raise ValueError('Each independent source head must receive a real gradient')
            torch.nn.utils.clip_grad_norm_(trainables, 1., error_if_nonfinite=True)
            optimizer.step()
            updates += 1
            total += losses.detach()
            if updates % 80 == 0:
                print('COUPLED_SOURCE_STEP', dataset, updates, losses.detach().tolist(), flush=True)
        history.append((total/len(schedule)).tolist())
        print('COUPLED_SOURCE_EPOCH', dataset, epoch+1, updates, history[-1], flush=True)
    torch.cuda.synchronize()
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS', dataset, flush=True)
        return
    proof.update(parameters=sum(p.numel() for p in model.parameters()),
                 trained_parameters=sum(p.numel() for p in trainables),
                 optimizer_updates=updates, source_losses_clean_practical=history,
                 preparation_seconds=prepared-start, fit_seconds=monotonic()-prepared,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (root/'model.pt').open('xb') as stream:
        torch.save(dict(model=model.state_dict(), proof=proof), stream)
    write(root/'fit.json', proof)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'smoke', 'fit', 'predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    pub = sub.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+name, required=True, type=Path)
    pub.add_argument('--dataset', required=True, choices=tuple(RUNS))
    args = parser.parse_args()
    if args.action == 'publish':
        dataset = args.dataset
        cache = source.registered.coverage.RUNS[dataset]
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(prior.screens.RUNS[dataset],),
                     additional_sources=(f'{cache}/fit.json', f'{cache}/legal-source-pairs.pt'))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected conjugate-frequency solve run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, prior.panel, gpu_index=GPUS[dataset],
                   minimum_free_mib=MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        adapt = partial(CoupledSolveRecovery, anchor=expected(dataset)['source_anchor'])
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS, views=VIEWS,
                     adapt=adapt, routing=ROUTING, screen_anchor='posterior')
    else:
        fit(rt, smoke=args.action == 'smoke')


if __name__ == '__main__':
    main()
