"""Verify prior-gain transmission and post-MAP amplitude on frozen receiver panels."""

import argparse
import os
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_joint_trajectory_run as parent
from experiments.pamf_lora_main.dura_real_gain_transport import METRICS, trace
from experiments.pamf_lora_main.publish import release, release_commit
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-r17-gain-transport-s2026122821-r01'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_transport_run'
core, swap = parent.core, parent.swap
COUNTS, RX, VIEWS, SEEDS = parent.COUNTS, parent.RX, parent.VIEWS, parent.SEEDS
ARMS = ('candidate', 'joint_replay', 'gain_disabled')
HISTORY = dict(lora=[parent.RUN], wisig=[parent.RUN])


def identity(dataset):
    return dict(run_id=RUN, dataset=dataset, source_only=True, target_read=False,
                parent=parent.RUN, new_updates=0, parent_model_seed=parent.FIT_SEEDS[dataset],
                source_tx_truth=0, source_V_reads=0, hard_pseudo_labels=0)


def bind(rt, weights_root):
    original, source, allowed, inherited, teacher = swap.budget.BASE.bind_source(rt)
    proof, weights = swap.budget.formal.fit_state(rt)
    device = swap.budget.BASE.DEVICE
    trusted = parent.TrustedStageRecovery(inherited, proof['source_anchor']).to(device).eval()
    with torch.no_grad():
        for key in parent.TRUST_BUFFERS:
            getattr(trusted, key).copy_(weights[key])
    model = parent.JointTrajectoryDura(trusted).to(device).eval().requires_grad_(False)
    model.priors.load_state_dict(torch.load(weights_root/'priors.pt', map_location=device, weights_only=True), strict=True)
    head = torch.load(weights_root/'context.pt', map_location=device, weights_only=True)
    for name, module in parent.trainable_components(model).items():
        module.load_state_dict(head[name], strict=True)
    return original, source, allowed, teacher, model


def trace_native(model, native, *, diagnostic=True):
    paired = native.ndim == 3
    if paired:
        if native.shape[1:] != (2, 256) or native.dtype != torch.float32:
            raise ValueError('Expected native float32 WiSig I/Q [B,2,256]')
        raw = complex_iq(native)
    else:
        if native.ndim != 2 or native.shape[1:] != (8192,) or native.dtype != torch.complex64:
            raise ValueError('Expected native complex64 LoRa I/Q [B,8192]')
        raw = native
    if not len(raw):
        raise ValueError('Expected a nonempty physical packet batch')
    output = trace(model, *model.observe(raw), diagnostic=diagnostic)
    results, evidence = output if diagnostic else ((output,), None)
    if paired:
        results = tuple(pair(value) for value in results)
    if any(value.shape != native.shape or value.dtype != native.dtype for value in results):
        raise ValueError('Gain transport modified the native IQ contract')
    return (results, evidence) if diagnostic else results[0]


def measure_summary(values):
    if values.ndim != 3 or values.shape[1:] != (2, len(METRICS)) or not np.isfinite(values).all():
        raise ValueError('Missing or nonfinite gain-transport evidence')
    numbers = np.quantile(values, (.10, .50, .90), axis=0).transpose(1, 2, 0)
    return [{name: bands.tolist() for name, bands in zip(METRICS, stage, strict=True)} for stage in numbers]


def source_readback(rt, model, source, allowed, teacher, dataset):
    device = swap.budget.BASE.DEVICE
    rng = np.random.default_rng(parent.FIT_SEEDS[dataset])
    storage = 'cpu' if dataset == 'lora' else device
    views, _, _, held = core.previous.source_pairs(rt, dataset, allowed, None, storage, rng,
        per_group=parent.coverage.PER_SESSION[dataset], reserve=parent.RESERVE)
    _, names = parent.source_coverage.source_domains(rt, source)
    if len(held) != len(names) * parent.RESERVE:
        raise ValueError('Fixed source U groups must match the frozen training run')
    indices = torch.as_tensor(held, dtype=torch.long, device=storage)
    samples = tuple(view[indices] for view in views)
    sample = samples[0][:2].to(device)
    native = pair(sample) if dataset == 'wisig' else sample
    replay, _ = trace_native(model, native)
    expected = model(native, readout=True)
    torch.testing.assert_close(replay[1], expected[1], atol=3e-6, rtol=0.)
    torch.testing.assert_close(replay[2], expected[3], atol=3e-6, rtol=0.)
    torch.testing.assert_close(replay[0], trace_native(model, native, diagnostic=False), atol=3e-6, rtol=0.)
    print('GAIN_TRANSPORT_REAL_SOURCE_SMOKE_PASS', dataset, flush=True)
    reference = torch.cat([teacher(raw.to(device)) for raw in samples[2].split(core.CACHE_BATCH[dataset])])
    soft = reference.softmax(-1)
    output = {}
    for view, raw in zip(('left', 'right', 'clean'), samples, strict=True):
        evidence, scores = [], []
        for batch in raw.split(core.CACHE_BATCH[dataset]):
            batch = batch.to(device)
            native = pair(batch) if dataset == 'wisig' else batch
            values, metrics = trace_native(model, native)
            if dataset == 'wisig':
                values = tuple(complex_iq(value) for value in values)
            evidence.append(np.from_dlpack(metrics.cpu()).copy())
            scores.append(teacher(torch.cat(values)).unflatten(0, (len(ARMS), len(batch))))
        data = np.concatenate(evidence)
        scores = torch.cat(scores, dim=1)
        cross_entropy = -(scores.log_softmax(-1) * soft).sum(-1)
        error = np.from_dlpack(cross_entropy.cpu()).copy()
        view_entry = dict(quantiles=measure_summary(data), source_cross_entropy=dict(zip(ARMS, error.mean(1).tolist())),
                          groups={})
        for index, name in enumerate(names):
            part = slice(index*parent.RESERVE, (index+1)*parent.RESERVE)
            view_entry['groups'][str(name)] = dict(count=parent.RESERVE,
                quantiles=measure_summary(data[part]), source_cross_entropy=dict(zip(ARMS, error[:, part].mean(1).tolist())))
        output[view] = view_entry
    return dict(source_only=True, count=len(held), metrics=METRICS, by_view=output)


def measure_b1(original, source, allowed, teacher, model, dataset):
    sample = original.joint.source_io.packet_arrays(source, allowed[:1], dataset)
    raw = original.joint.as_complex(np.array(sample, copy=True))
    native = pair(raw) if dataset == 'wisig' else raw

    def classify():
        result = trace_native(model, native, diagnostic=False)
        return teacher(complex_iq(result) if dataset == 'wisig' else result).argmax(-1)

    for _ in range(5):
        classify()
    elapsed = []
    for _ in range(12):
        torch.cuda.synchronize()
        start = monotonic()
        classify()
        torch.cuda.synchronize()
        elapsed.append((monotonic()-start)*1000.)
    return dict(median_ms=float(np.median(elapsed)), p95_ms=float(np.quantile(elapsed, .95)),
                scope='GPU-resident native IQ through post-MAP restoration and original default head')


@torch.no_grad()
def worker(rt, dataset, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected one registered physical device')
    numerical_policy()
    rt = dict(rt, dataset=dataset)
    root = Path(rt['run_root']) / dataset
    before = Path(rt['project']) / 'runs' / parent.RUN / dataset
    registered, archived = parent.frozen(before, dataset)
    start = monotonic()
    original, source, allowed, teacher, model = bind(rt, before)
    source_result = source_readback(rt, model, source, allowed, teacher, dataset)
    write(root/'source.json', source_result)
    write(root/'source-b1.json', measure_b1(original, source, allowed, teacher, model, dataset))
    write(root/'fit.json', dict(identity(dataset), status='FIT_FROZEN', selection='unchanged frozen parent weights',
        source_holdout_rows=source_result['count'], source_readback_seconds=monotonic()-start,
        parameters=sum(p.numel() for p in model.parameters()), trainable_parameters=0))
    fixed = dict(registered, run_id=RUN, excluded_panels=HISTORY[dataset], replayed_panel=parent.RUN)
    write(root/'panel.json', fixed)
    batch = read(before/'source-b1.json')['batch']
    output, measurement = {}, {}
    torch.cuda.reset_peak_memory_stats()
    done = monotonic()
    for view, batches in parent.target_batches(rt, fixed, batch):
        labels, values = [], []
        for raw in batches:
            wave = original.joint.as_complex(np.array(raw, copy=True))
            native = pair(wave) if dataset == 'wisig' else wave
            waves, metrics = trace_native(model, native)
            if dataset == 'wisig':
                waves = tuple(complex_iq(item) for item in waves)
            logits = torch.stack([teacher(wave) for wave in waves])
            if not bool(logits.isfinite().all()):
                raise ValueError('Nonfinite default-head prediction')
            decision_tensor = logits.argmax(-1).to(torch.int16)
            decisions = np.from_dlpack(decision_tensor.cpu()).copy()
            labels.append(decisions)
            values.append(np.from_dlpack(metrics.cpu()).copy())
        output.update({f'{view}__{name}': item for name, item in zip(ARMS, np.concatenate(labels, axis=1), strict=True)})
        for new, old in (('joint_replay', 'candidate'), ('gain_disabled', 'gain_disabled')):
            if not np.array_equal(output[f'{view}__{new}'], archived[old][view]):
                raise ValueError(f'Frozen archive replay differs in {dataset} {view} {new}')
        measurement[view] = np.concatenate(values)
        print('OBSERVATION_INCREMENT_VIEW', dataset, view, COUNTS[dataset], flush=True)
    core.validate(output, dataset, counts=COUNTS, arm_names=ARMS, views=VIEWS)
    with (root/'predictions.npz').open('xb') as stream:
        np.savez_compressed(stream, **output)
    with (root/'mechanism-arrays.npz').open('xb') as stream:
        np.savez_compressed(stream, **measurement)
    write(root/'mechanism.json', dict(metrics=METRICS, quantile_order=[.10,.50,.90],
          views={k: measure_summary(v) for k,v in measurement.items()}, build_batch=batch,
          exact_replay=True, prediction_seconds=monotonic()-done, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()))
    write(root/'screen-frozen.json', dict(run_id=RUN, dataset=dataset, count=COUNTS[dataset], arms=list(ARMS),
          views=list(VIEWS[dataset]), status='PREDICTIONS_FROZEN', target_truth_read=False, target_fitting=False))


def frozen(root, dataset):
    fixed, arms = core.frozen(root, dataset, run_id=RUN, counts=COUNTS, arm_names=ARMS, seeds=SEEDS,
                             fit_contract=identity, excluded_panels=HISTORY, receivers=RX, views=VIEWS)
    meta = read(root/'mechanism.json')
    if fixed.get('replayed_panel') != parent.RUN or not meta.get('exact_replay') or set(meta['views']) != set(VIEWS[dataset]):
        raise ValueError('Expected registered prior run and exact same-row replay before independent truth')
    return fixed, arms


def score(args):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scoring

    def post_map_summary(dataset, predictions, labels, *, receiver, seed):
        result = parent.summarize(dataset, predictions, labels, receiver=receiver, seed=seed)
        result.update(run_id=RUN, matched_history_replayed=True, formal_acceptance_complete=False)
        return result

    side = args.dataset
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU truth-last scoring requires a new output')
    fixed, arms = frozen(args.screen, side)
    frozen(args.other_screen, 'wisig' if side == 'lora' else 'lora')
    candidate = arms.pop('candidate')
    if side == 'lora':
        result = scoring.score_lora(args, fixed, candidate, additional=arms, summarize=post_map_summary, views=VIEWS[side])
    else:
        result = scoring.score_wisig(args, fixed, candidate, additional=arms, summarize=post_map_summary,
                                     verify_receiver=True, views=VIEWS[side])
    write(args.output, result)


def publish(args):
    context = read(args.context)
    rt = {key: context[key] for key in swap.RUNTIME_KEYS if key in context}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    target = releases/'20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    base = swap.budget.BASE
    dependencies = [target, releases/(base.FORMAL_PARENT+'-release')]
    for side in swap.DATASETS:
        dependencies.extend((runs/parent.RUN/side, runs/swap.budget.short.RUNS[side],
                             runs/base.PARENT/side, runs/base.CACHE/side, runs/parent.coverage.RUNS[side]))
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(args.repo), run_root=str(runs/RUN),
              release_root=str(releases/(RUN+'-release')), native_target_root=str(target),
              external_releases=list(map(str, dependencies)))
    release(args.repo, args.output, rt, args.ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('dispatch').add_argument('runtime', type=Path)
    job = sub.add_parser('worker')
    job.add_argument('runtime', type=Path)
    job.add_argument('dataset', choices=swap.DATASETS)
    job.add_argument('gpu', type=int, choices=swap.budget.GPU_PRIORITY)
    pub = sub.add_parser('publish')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name, type=Path, required=True)
    sc = sub.add_parser('score')
    sc.add_argument('--dataset', choices=swap.DATASETS, required=True)
    for name in ('screen','other-screen','output','project','dataset-root','control-root','historical-root'):
        sc.add_argument('--'+name, type=Path, required=name in ('screen','other-screen','output'))
    args = parser.parse_args()
    if args.action == 'score':
        score(args)
    elif args.action == 'publish':
        publish(args)
    else:
        rt = read(args.runtime)
        if (rt.get('run_id'), rt.get('runner')) != (RUN, MODULE):
            raise ValueError('Wrong gain transport runtime')
        if args.action == 'dispatch':
            swap.dispatch(rt, args.runtime, verify=frozen, reuse_lora=False)
        else:
            worker(rt, args.dataset, args.gpu)


if __name__ == '__main__':
    main()
