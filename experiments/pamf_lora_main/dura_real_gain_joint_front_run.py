"""Fit a matched real-gain coarse waveform, R07 action and DURA trajectory."""

import argparse
from functools import partial
from pathlib import Path
from time import monotonic

import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_source_stable_metric_run as screen
from experiments.pamf_lora_main.dura_real_gain_joint_front import (
    BANDS, CLEAN_QUANTILE, COARSE_WEIGHT, FRONT_LR, GAIN_LR, JointFrontRecovery, LORA_EDIT,
    LORA_LIKELIHOOD_RATIO, MAX_GAIN, PRIOR_LR, PROJECTION_WEIGHT, REGRET_WEIGHT, STAGES,
    VARIANCE_WEIGHT, WISIG_EDIT, training_loss,
)


base, shared = screen.base, screen.shared
RUNS = {'lora': '20261202-phase1-lora-joint-front-s2026121381-r01',
        'wisig': '20261202-phase1-wisig-joint-front-s2026121389-r01'}
SEEDS = {'lora': 2026121381, 'wisig': 2026121389}
BATCH = {'lora': 8, 'wisig': 96}
EPOCHS = {'lora': 1, 'wisig': 6}


def expected(dataset):
    lora = dataset == 'lora'
    original = shared.detail.expected(dataset)
    for key in ('levels', 'clean_edit_fraction', 'edit_limit'):
        del original[key]
    return dict(original, method='joint_real_gain_coarse_and_action_dura',
                seed=SEEDS[dataset], epochs=EPOCHS[dataset], fit_batch=BATCH[dataset],
                source_U=screen.MULTIPLIER * original['source_U'],
                source_per_session=screen.MULTIPLIER * original['source_per_session'],
                expanded_source_bank=screen.EXTENSION_RUNS[dataset],
                initialization='source_R02_R07_and_new_LoRa_priors' if lora else 'source_R02_R07_and_last_two_R17_priors',
                R02_R07_frozen=False, separate_frozen_reference=True,
                practical_stages=STAGES, cg_steps_per_stage=2, coarse_frequency_bands=BANDS,
                coarse_gain_cap=MAX_GAIN, relative_edit_cap=LORA_EDIT if lora else WISIG_EDIT,
                likelihood_ratio_cap=LORA_LIKELIHOOD_RATIO if lora else None,
                R07_likelihood='scalar_variance', source_clean_severity_quantile=CLEAN_QUANTILE,
                front_lr=FRONT_LR, prior_lr=PRIOR_LR, gain_lr=GAIN_LR,
                coarse_loss_weight=COARSE_WEIGHT, projection_loss_weight=PROJECTION_WEIGHT,
                variance_loss_weight=VARIANCE_WEIGHT, anchor_regret_weight=REGRET_WEIGHT,
                low_severity_readout='exact_frozen_original_anchor', control='same_weight_no_coarse_gain')


@torch.no_grad()
def prepare(model, waves, batch, per_session):
    anchors, clean_severity = [], []
    for start in range(0, len(waves[0]), batch):
        raw = torch.cat(tuple(x[start:start + batch] for x in (waves[1], waves[2], waves[0]))).to(base.DEVICE)
        reference, severity = model.baseline(raw)
        anchors.append(reference.unflatten(0, (3, -1)).cpu())
        clean_severity.append(severity.chunk(3)[2].cpu())
        end = start + len(raw) // 3
        if start == 0 or end % 960 == 0 or end == len(waves[0]):
            print('FROZEN_SOURCE_ANCHORS', end, len(waves[0]), flush=True)
    limit = torch.quantile(torch.cat(clean_severity).reshape(-1, per_session), CLEAN_QUANTILE, dim=1).max()
    model.clean_limit.copy_(limit)
    return torch.cat(anchors, dim=1), float(limit)


def fit(rt, *, smoke):
    numerical_policy()
    dataset, root = rt['dataset'], Path(rt['run_root'])
    proof, start = expected(dataset), monotonic()
    torch.manual_seed(proof['seed'])
    archive, source, ids, original, _ = base.bind_source(rt, teacher_factory=lambda *args: None)
    waves = screen.reuse_expanded_pairs(rt, archive, source, ids, proof, smoke=smoke,
                                        extension_runs=screen.EXTENSION_RUNS)
    clean, left, right = waves
    model = JointFrontRecovery(original, proof['source_anchor']).to(base.DEVICE).eval()
    anchors, limit = prepare(model, waves, 16 if dataset == 'lora' else 128,
                             1 if smoke else proof['source_per_session'])
    if smoke:
        raw = left.to(base.DEVICE)
        _, local, posterior, _ = base.native_parts(original, raw, dataset)
        reference = local if dataset == 'lora' else posterior
        torch.testing.assert_close(anchors[0].to(base.DEVICE), reference, rtol=3e-4, atol=1e-5)
        output = model.recover(raw)
        if not all(bool(x.isfinite().all()) for x in output):
            raise FloatingPointError('The original-checkpoint front reconciliation was nonfinite')
        native = raw if dataset == 'lora' else torch.view_as_real(raw).transpose(1, 2).contiguous()
        forward, _, _, _ = base.native_parts(model, raw, dataset, routing=shared.ROUTING)
        torch.testing.assert_close(forward, output[0], rtol=0, atol=0)
        if model(native).shape != native.shape or model(native).dtype != native.dtype:
            raise ValueError('The front fusion changed the native interface')

    actions = list(model.fit_coarse.parameters()) + list(model.fit_action.parameters())
    priors, gain = list(model.prior_stages.parameters()), list(model.gain.parameters())
    optimizer = torch.optim.AdamW([dict(params=actions, lr=FRONT_LR), dict(params=priors, lr=PRIOR_LR),
                                   dict(params=gain, lr=GAIN_LR)], weight_decay=1e-4)
    parameters = actions + priors + gain
    rng = torch.Generator().manual_seed(proof['seed'])
    prepared = monotonic()
    history, updates = [], 0
    for epoch in range(1 if smoke else proof['epochs']):
        total = torch.zeros(2, device=base.DEVICE)
        schedule = torch.randperm(len(clean), generator=rng).split(proof['fit_batch'])
        for rows in schedule:
            target = clean.index_select(0, rows)
            raw = torch.cat((left.index_select(0, rows), right.index_select(0, rows), target)).to(base.DEVICE)
            reference = anchors.index_select(1, rows).flatten(0, 1).to(base.DEVICE)
            loss = torch.stack(training_loss(model, raw, reference, target.to(base.DEVICE)))
            optimizer.zero_grad(set_to_none=True)
            loss.sum().backward()
            if not updates:
                parts = (('R02', model.fit_coarse.parameters()), ('R07', model.fit_action.parameters()),
                         ('priors', priors), ('real gain', gain))
                for name, component in parts:
                    if not any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in component):
                        raise ValueError(f'Expected a real source gradient for {name}')
                if model.fit_action.global_head.weight.grad is None:
                    raise ValueError('Expected gradients in the actual R07 global action')
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach()
            updates += 1
            if updates % 80 == 0:
                print('JOINT_FRONT_SOURCE_STEP', dataset, updates, loss.tolist(), flush=True)
        history.append((total / len(schedule)).tolist())
        print('JOINT_FRONT_SOURCE_EPOCH', dataset, epoch + 1, updates, history[-1], flush=True)
    torch.cuda.synchronize()
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS', dataset, flush=True)
        return
    proof.update(source_clean_severity_limit=limit, optimizer_updates=updates, source_losses_clean_practical=history,
                 parameters=sum(p.numel() for p in model.parameters()), trained_parameters=sum(p.numel() for p in parameters),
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
    publish, truth = sub.add_parser('publish'), sub.add_parser('score')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, required=True, type=Path)
    for name in ('screen', 'other-screen', 'output', 'control-root', 'historical-root', 'dataset-root', 'project'):
        truth.add_argument('--' + name, type=Path, required=name in ('screen', 'other-screen', 'output'))
    for action in (publish, truth):
        action.add_argument('--dataset', required=True, choices=tuple(RUNS))
    args = parser.parse_args()
    if args.action == 'publish':
        dataset = args.dataset
        cache = shared.source.registered.coverage.RUNS[dataset]
        extension = screen.EXTENSION_RUNS[dataset]
        history = screen.LORA_PANEL if dataset == 'lora' else shared.prior.screens.RUNS[dataset]
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(history,),
                     additional_sources=(f'{cache}/fit.json', f'{cache}/legal-source-pairs.pt',
                                         f'{extension}/expanded-source.json', f'{extension}/new-source-pairs.pt'))
        return
    if args.action == 'score':
        screen.panels.score(args, comparison='no_coarse_gain', policy=screen.POLICY, view_sets=screen.VIEWS,
                            require_original_anchor=args.dataset == 'wisig')
        return
    runtime = read(args.runtime)
    dataset = runtime['dataset']
    if runtime['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected joint-front run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, runtime, __spec__.name, screen.panel, gpu_index=shared.GPUS[dataset],
                   minimum_free_mib=shared.MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        adapter = partial(JointFrontRecovery, anchor=expected(dataset)['source_anchor'])
        base.predict(runtime, fit_contract=expected, receivers=screen.RECEIVERS, counts=screen.POLICY['counts'],
                     views=screen.VIEWS[dataset], adapt=adapter, routing=shared.ROUTING, screen_anchor='posterior')
    else:
        fit(runtime, smoke=args.action == 'smoke')


if __name__ == '__main__':
    main()
