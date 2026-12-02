"""Fit one terminal blend per dataset and score the worst-receiver panels truth-last."""

import argparse
import os
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, tensor, write
from experiments.pamf_lora_main import dura_real_gain_budget_stage_swap as swap
from experiments.pamf_lora_main.dura_real_gain_terminal_blend import TerminalPriorBlend
from experiments.pamf_lora_main.publish import release, release_commit
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-r17-terminal-band-blend-s2026122381-r01'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_terminal_blend_run'
RX = {'lora': 'n210_3', 'wisig': '14-7'}
SEEDS = {'lora': 2026122381, 'wisig': 2026122389}
VIEWS = dict(lora=swap.VIEWS, wisig=(*swap.VIEWS, 'practical_low_suburban'))
SOURCE_BATCH = {'lora': 4, 'wisig': 12}
SOURCE_READOUT = {'lora': 12, 'wisig': 96}
SOURCE_PER_GROUP, HOLDOUT_PER_GROUP, STEPS = 64, 16, 240


def panel(rt, dataset):
    seed, count = SEEDS[dataset], swap.COUNTS[dataset]
    rng = np.random.default_rng(seed)
    fixed = dict(run_id=RUN, status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RX[dataset],
                 count=count, seed=seed, historic_exposure=True)
    if dataset == 'lora':
        rows = rng.choice(2000, count, replace=False)
        return dict(fixed, blind_order_indices=rows.tolist())

    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    runs = Path(rt['project']) / 'runs'
    ids = np.load(runs / REFERENCE / 'physical_ids.npy', allow_pickle=False)
    previous, _ = swap.frozen(runs / swap.RUN / 'wisig', 'wisig')
    pool = receiver_indices(ids, swap.WISIG_RX_INDEX)
    available = np.setdiff1d(pool, previous['reference_indices'])
    if len(pool) != 24000 or len(available) != 22800 or ids[previous['reference_indices']].tolist() != previous['physical_ids']:
        raise ValueError('Expected the true 14-7 rows excluding the preceding fixed screen')
    rows = rng.choice(available, count, replace=False)
    return dict(fixed, reference_indices=rows.tolist(), physical_ids=ids[rows].tolist(),
                receiver_index=swap.WISIG_RX_INDEX, excluded_panel=swap.RUN)


def fit_identity(dataset):
    return dict(run_id=RUN, dataset=dataset, seed=SEEDS[dataset], steps=STEPS,
                source_only=True, hard_pseudo_labels=0, target_read=False)


def load_pair_cache(rt, dataset, allowed, *, mmap):
    from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage as coverage
    from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage_run as source_run

    folder = Path(rt['project']) / 'runs' / source_run.RUNS[dataset]
    proof = source_run.expected(dataset)
    receipt = read(folder / 'fit.json')
    if any(receipt.get(k) != v for k, v in proof.items()):
        raise ValueError('Expected the registered legal source U pair cache')
    cache = torch.load(str(folder / 'legal-source-pairs.pt'), map_location='cpu', weights_only=True, mmap=mmap)
    n, per, groups = (proof[key] for key in ('source_U', 'source_per_session', 'source_sessions'))
    physical = np.asarray(cache['physical_u_rows'], dtype=np.int64)
    if (physical.shape != (n,) or len(np.unique(physical)) != n or not np.isin(physical, allowed).all()
            or not np.array_equal(cache['source_group_rows'], np.repeat(np.arange(groups), per))
            or cache['namespace'] != coverage.NAMESPACE):
        raise ValueError('Source pair cache does not match the frozen source U rows and groups')
    waves = tuple(cache[key] for key in ('left', 'right', 'clean'))
    width = 8192 if dataset == 'lora' else 256
    if any(a.shape != (n, width) or a.dtype != torch.complex64 for a in waves):
        raise ValueError('Expected reference-native clean and two paired practical source views')
    return cache, n, per, groups


def source_pairs(rt, dataset, allowed, teacher, device, rng, *, per_group=SOURCE_PER_GROUP, reserve=HOLDOUT_PER_GROUP):
    cache, n, per, groups = load_pair_cache(rt, dataset, allowed, mmap=teacher is None)
    waves = tuple(cache[key] for key in ('left', 'right', 'clean'))
    selected = np.stack([g * per + rng.choice(per, per_group, replace=False) for g in range(groups)])
    take = tensor(selected.reshape(-1))
    views = tuple(a.index_select(0, take).to(device) for a in waves)
    clean_logits = None
    if teacher is not None:
        logits = cache['clean_logits']
        if logits.shape != (n, swap.CLASSES[dataset]) or logits.dtype != torch.float32:
            raise ValueError('Expected cached soft scores from the registered frozen source default head')
        clean_logits = logits.index_select(0, take).to(device)
        probe = torch.arange(0, len(take), per_group, device=device)
        with torch.no_grad():
            torch.testing.assert_close(teacher(views[2][probe]), clean_logits[probe], atol=1e-5, rtol=1e-5)
    fit_count = per_group - reserve
    group_offsets = np.arange(groups)[:, None] * per_group
    training = group_offsets + np.arange(fit_count)
    holdout = (group_offsets + np.arange(fit_count, per_group)).reshape(-1)
    print('VERIFIED_PAIRED_SOURCE_CACHE', dataset, len(take), flush=True)
    return views, clean_logits, training, holdout


def restore(model, raw, dataset):
    native = pair(raw) if dataset == 'wisig' else raw
    result = model(native)
    if result.shape != native.shape or result.dtype != native.dtype:
        raise ValueError('Recovery changed the native input/output contract')
    return complex_iq(result) if dataset == 'wisig' else result


def fit_loss(restored, original, scores, reference, baseline):
    soft = reference.softmax(-1)
    current = -(soft * scores.log_softmax(-1)).sum(-1)
    before = -(soft * baseline.log_softmax(-1)).sum(-1)
    excess = (current - before).relu()
    agreement = (soft * baseline.softmax(-1)).sum(-1)
    clean_edit = (restored[2] - original[2]).abs().square().mean(-1)
    clean_edit = clean_edit / original[2].abs().square().mean(-1).clamp_min(1e-8)
    return (current[:2].mean() + 3. * (agreement[:2] * excess[:2]).mean()
            + 4. * excess[2].mean() + .2 * clean_edit.mean())


@torch.no_grad()
def source_scores(waves, model, teacher, dataset):
    return torch.stack([torch.cat([teacher(restore(model, block, dataset))
                                  for block in view.split(SOURCE_READOUT[dataset])]) for view in waves])


def fit(rt, root, short, model, teacher, allowed):
    dataset, device = rt['dataset'], swap.budget.BASE.DEVICE
    rng = np.random.default_rng(SEEDS[dataset])
    views, label_scores, training, holdout = source_pairs(rt, dataset, allowed, teacher, device, rng)
    sample = views[0][:2]
    with torch.no_grad():
        # A zero terminal edit must reproduce the original native recovery exactly.
        same_prior = {f'alternate.{key}': value for key, value in short.original.physical.priors[-1].state_dict().items()}

        def unchanged(native):
            return torch.func.functional_call(model, same_prior, (native,))

        torch.testing.assert_close(restore(unchanged, sample, dataset), restore(short, sample, dataset), atol=0, rtol=0)
    smoke = teacher(restore(model, sample, dataset)).log_softmax(-1)
    smoke_loss = -(label_scores[:2].softmax(-1) * smoke).sum(-1).mean()
    gradient, = torch.autograd.grad(smoke_loss, model.blend[-1].bias)
    if not bool(smoke.isfinite().all() and gradient.isfinite().all()) or gradient.abs().sum().item() == 0:
        raise RuntimeError('Real source no-query smoke requires finite IQ, logits and nonzero gate gradient')
    print('TERMINAL_BLEND_REAL_SOURCE_SMOKE_PASS', dataset, flush=True)

    from experiments.pamf_lora_main.dura_real_gain_unified_source_coverage import balanced_schedule

    start = monotonic()
    torch.cuda.reset_peak_memory_stats()
    baseline = source_scores(views, short, teacher, dataset)
    groups, per = training.shape
    schedule = balanced_schedule(groups, per, STEPS, SOURCE_BATCH[dataset], rng)
    schedule = tensor(training.reshape(-1)[schedule], device)
    optim = torch.optim.AdamW(model.blend.parameters(), lr=.003, weight_decay=.01)
    for step, selection in enumerate(schedule, start=1):
        received = torch.stack([view[selection] for view in views])
        restored = restore(model, received.flatten(0, 1), dataset).reshape_as(received)
        scores = teacher(restored.flatten(0, 1)).unflatten(0, received.shape[:2])
        loss = fit_loss(restored, received, scores, label_scores[selection], baseline[:, selection])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.blend.parameters(), 1.0, error_if_nonfinite=True)
        optim.step()
        if step == 1 or step % 40 == 0:
            print('TERMINAL_BLEND_FIT', dataset, step, float(loss.detach()), flush=True)
    torch.cuda.synchronize()
    elapsed, peak = monotonic() - start, torch.cuda.max_memory_allocated()
    reserve = tensor(holdout, device)
    after = source_scores(tuple(v[reserve] for v in views), model, teacher, dataset)
    soft = label_scores[reserve].softmax(-1)
    metric = lambda logits: (-(soft * logits.log_softmax(-1)).sum(-1)).mean(1).tolist()
    with (root / 'gate.pt').open('xb') as stream:
        torch.save(model.blend.state_dict(), stream)
    write(root / 'fit.json', dict(fit_identity(dataset), status='FIT_FROZEN', selection='fixed final step',
                                   training_rows=int(training.size), source_holdout_rows=len(holdout),
                                   source_holdout_view_order=['left', 'right', 'clean'],
                                   source_holdout_cross_entropy_before=metric(baseline[:, reserve]),
                                   source_holdout_cross_entropy_after=metric(after), train_seconds=elapsed,
                                   peak_cuda_allocated_bytes=peak, trainable_parameters=sum(p.numel() for p in model.blend.parameters()),
                                   parameters=sum(p.numel() for p in model.parameters())))


def target_batches(rt, fixed, batch):
    if fixed['dataset'] == 'lora':
        return swap.target_batches(rt, fixed, batch)
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import wisig_observations

    return ((view, (iq[i:i + batch] for i in range(0, len(iq), batch)))
            for view, iq in wisig_observations(rt, fixed, views=VIEWS['wisig']))


@torch.no_grad()
def predict(rt, root, original, source, allowed, model, teacher):
    dataset = rt['dataset']
    saved = torch.load(root / 'gate.pt', weights_only=True, map_location=swap.budget.BASE.DEVICE)
    model.blend.load_state_dict(saved, strict=True)
    model.requires_grad_(False).eval()

    def classify(raw):
        wave = original.joint.as_complex(np.array(raw, copy=True))
        restored = restore(model, wave, dataset)
        logits = teacher(restored)
        if logits.shape != (len(wave), swap.CLASSES[dataset]) or not bool(restored.isfinite().all() and logits.isfinite().all()):
            raise ValueError('Recovered IQ and frozen default-head outputs must be finite and match the contract')
        return np.from_dlpack(logits.argmax(-1).to(torch.int16).cpu()).copy()

    sample = original.joint.source_io.packet_arrays(source, allowed[:2], dataset)
    batch = swap.budget.formal.source_smoke(classify, sample, dataset)
    for _ in range(5):
        classify(sample[:1])
    latency = []
    for _ in range(12):
        torch.cuda.synchronize()
        start = monotonic()
        classify(sample[:1])
        torch.cuda.synchronize()
        latency.append(1000. * (monotonic() - start))
    write(root / 'source-b1.json', dict(batch=batch, median_ms=float(np.median(latency)),
                                       p95_ms=float(np.quantile(latency, .95)), scope='native IQ to frozen default head'))
    fixed = panel(rt, dataset)
    write(root / 'panel.json', fixed)
    predictions = {}
    for view, batches in target_batches(rt, fixed, batch):
        predictions[view] = np.concatenate([classify(raw) for raw in batches])
        print('TERMINAL_BLEND_VIEW', dataset, view, len(predictions[view]), flush=True)
    validate(predictions, dataset)
    with (root / 'predictions.npz').open('xb') as stream:
        np.savez_compressed(stream, **predictions)
    write(root / 'screen-frozen.json', dict(run_id=RUN, dataset=dataset, count=swap.COUNTS[dataset],
          views=list(VIEWS[dataset]), status='PREDICTIONS_FROZEN', target_truth_read=False, target_fitting=False))


def worker(rt, dataset, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('One registered physical CUDA device per worker')
    numerical_policy()
    torch.manual_seed(SEEDS[dataset])
    rt = dict(rt, dataset=dataset)
    root = Path(rt['run_root']) / dataset
    original, source, allowed, teacher, short, alternatives = swap.bind(rt)
    short.requires_grad_(False).eval()
    model = TerminalPriorBlend(short, alternatives['candidate']).to(swap.budget.BASE.DEVICE).eval()
    fit(rt, root, short, model, teacher, allowed)
    predict(rt, root, original, source, allowed, model, teacher)


def validate(predictions, dataset):
    if set(predictions) != set(VIEWS[dataset]) or any(
            value.shape != (swap.COUNTS[dataset],) or value.dtype != np.int16
            or ((value < 0) | (value >= swap.CLASSES[dataset])).any() for value in predictions.values()):
        raise ValueError('Expected exactly the fixed native target screen decision vectors')


def frozen(root, dataset):
    marker, fixed, fit_proof = (read(root / f'{name}.json') for name in ('screen-frozen', 'panel', 'fit'))
    identity = dict(run_id=RUN, dataset=dataset, count=swap.COUNTS[dataset])
    if any(fixed.get(k) != v or marker.get(k) != v for k, v in identity.items()):
        raise ValueError('Wrong frozen candidate/panel identity')
    expected = dict(status='PREDICTIONS_FROZEN', target_truth_read=False, target_fitting=False, views=list(VIEWS[dataset]))
    if any(marker.get(k) != v for k, v in expected.items()):
        raise ValueError('Target decisions must close before scoring')
    if (fixed.get('status'), fixed.get('receiver'), fixed.get('seed')) != ('FIXED_BEFORE_PREDICTION', RX[dataset], SEEDS[dataset]):
        raise ValueError('Wrong target panel or selection seed')
    if dataset == 'wisig' and fixed.get('receiver_index') != swap.WISIG_RX_INDEX:
        raise ValueError('Wrong WiSig receiver mapping')
    if any(fit_proof.get(k) != v for k, v in dict(fit_identity(dataset), status='FIT_FROZEN').items()):
        raise ValueError('Registered source-only fit has not closed')
    with np.load(root / 'predictions.npz', allow_pickle=False) as archive:
        output = dict(archive)
    validate(output, dataset)
    return fixed, output


def summarize(dataset, predictions, labels, *, receiver, seed):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scoring

    result = scoring.finish(dataset, predictions, labels, receiver=receiver, seed=seed)
    candidate = predictions['candidate']
    result['run_id'] = RUN
    result['views'] = list(VIEWS[dataset])
    result['accuracy_percent'] = {name: {v: float(100 * (values[v] == labels).mean()) for v in VIEWS[dataset]}
                                  for name, values in predictions.items()}
    result['paired_by_view'] = {v: {name: scoring.paired(candidate[v], values[v], labels, seed)
                                   for name, values in predictions.items() if name != 'candidate'}
                                for v in VIEWS[dataset]}
    return result


def score(args):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scoring

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU scoring requires an unused output')
    dataset = args.dataset
    fixed, candidate = frozen(args.screen, dataset)
    frozen(args.other_screen, 'wisig' if dataset == 'lora' else 'lora')
    previous = dict(short_1200=swap.archived(args.short, dataset, fixed, swap.budget.short.RUNS[dataset], views=VIEWS[dataset]),
                    long_4800=swap.archived(args.long, dataset, fixed, swap.budget.RUN, views=VIEWS[dataset]))
    if dataset == 'lora':
        result = scoring.score_lora(args, fixed, candidate, additional=previous, summarize=summarize)
    else:
        result = scoring.score_wisig(args, fixed, candidate, additional=previous, summarize=summarize,
                                     verify_receiver=True, views=VIEWS[dataset])
    write(args.output, result)


def publish(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_unified_source_coverage_run import RUNS as caches

    context = read(args.context)
    rt = {k: context[k] for k in swap.RUNTIME_KEYS if k in context}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    dependencies = [runs / swap.RUN / 'wisig', runs / REFERENCE, releases / (swap.budget.BASE.FORMAL_PARENT + '-release')]
    for dataset in swap.DATASETS:
        dependencies += [runs / swap.budget.short.RUNS[dataset], runs / swap.budget.RUN / dataset,
                         runs / swap.budget.BASE.PARENT / dataset, runs / swap.budget.BASE.CACHE / dataset,
                         runs / caches[dataset]]
    target = releases / '20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(args.repo), run_root=str(runs / RUN),
              release_root=str(releases / (RUN + '-release')), native_target_root=str(target),
              external_releases=list(map(str, dependencies)))
    release(args.repo, args.output, rt, args.ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('dispatch').add_argument('runtime', type=Path)
    gpu = sub.add_parser('worker')
    gpu.add_argument('runtime', type=Path)
    gpu.add_argument('dataset', choices=swap.DATASETS)
    gpu.add_argument('gpu', type=int, choices=swap.budget.GPU_PRIORITY)
    upload = sub.add_parser('publish')
    for key in ('repo', 'output', 'context', 'ssh-config'):
        upload.add_argument('--' + key, type=Path, required=True)
    audit = sub.add_parser('score')
    audit.add_argument('--dataset', choices=swap.DATASETS, required=True)
    for key in ('screen', 'other-screen', 'short', 'long', 'output', 'project', 'dataset-root', 'control-root', 'historical-root'):
        audit.add_argument('--' + key, type=Path, required=key in ('screen', 'other-screen', 'short', 'long', 'output'))
    args = parser.parse_args()
    if args.action == 'publish':
        publish(args)
    elif args.action == 'score':
        score(args)
    else:
        rt = read(args.runtime)
        if (rt.get('run_id'), rt.get('runner')) != (RUN, MODULE):
            raise ValueError('Wrong terminal blend runtime')
        if args.action == 'dispatch':
            swap.dispatch(rt, args.runtime, verify=frozen, reuse_lora=False)
        else:
            worker(rt, args.dataset, args.gpu)


if __name__ == '__main__':
    main()
