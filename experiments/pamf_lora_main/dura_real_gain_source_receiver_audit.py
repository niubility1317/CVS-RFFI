"""Compare a fixed native fusion against matched controls on each source V receiver."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib import import_module
from pathlib import Path, PurePosixPath
import multiprocessing
import os
import sys

import numpy as np

from experiments.cric_dura_comparison.io import read, write


RUNS = {
    'lora': '20261202-phase1-lora-practical-flow-source-rx-audit-s2026121101-r01',
    'wisig': '20261202-phase1-wisig-practical-flow-source-rx-audit-s2026121109-r04',
}
SEEDS = {'lora': 2026121101, 'wisig': 2026121109}
VIEWS = ('clean', 'practical_low_urban', 'practical_low_suburban')
MODES = ('candidate', 'direct', 'dura', 'real_gain', 'native_anchor')
RX = {'lora': ('b200_1', 'b200_mini_1', 'b210_1', 'pluto_1', 'rtl_1'),
      'wisig': ('1', '3', '4', '6', '8')}
PER_RECEIVER = {'lora': 160, 'wisig': 360}
GPUS = {'lora': (3, 0, 5, 7, 6), 'wisig': 1}
MINIMUM_FREE_MIB = {'lora': 8192, 'wisig': 6144}
BATCH = {'lora': 8, 'wisig': 48}
LORA_GAIN = '20261128-phase1-lora-raw8192-frequency-quadrature-s2026113037-r01'
WISIG_CACHE = '20261019-phase1-reception-restoration-selfsup-manysig-m6-r02'
WISIG_TRUTH = 'data_caches/phase1_manysig_reference_20261019/source_cache/V'


def locations(project, dataset):
    if dataset == 'lora':
        log = project/'runs'/LORA_GAIN/'frequency_inphase_native'/'fit-inputs.json'
        return Path(read(log)['source_root']), None
    return project/WISIG_TRUTH, project/'runs'/WISIG_CACHE/'cache'/'validation_full'


def receiver_rows(receivers, names, per_receiver, seed):
    rng = np.random.default_rng(seed)
    ordered = []
    for name in names:
        available = np.flatnonzero(receivers == name)
        if len(available) < per_receiver:
            raise ValueError(f'Insufficient registered source V coverage for {name}')
        ordered.extend(np.sort(rng.choice(available, per_receiver, replace=False)).tolist())
    return np.asarray(ordered, dtype=np.int64)


def panel(rt):
    dataset = rt['dataset']
    source, cache = locations(Path(rt['project']), dataset)
    names = RX[dataset]
    if dataset == 'lora':
        contract = read(source/'contract.json')
        with np.load(source/'V_metadata.npz', allow_pickle=False) as meta:
            ids, codes = meta['ids'], meta['rx_i']
        if (contract['source_receivers'] != list(names) or ids.tolist() != contract['role_ids']['V']
                or ((codes < 0) | (codes >= len(names))).any()):
            raise ValueError('Unexpected registered LoRa source V roles')
        receivers = np.asarray(names)[codes]
        days = np.zeros(len(ids), dtype=np.int16)
    else:
        ids, receivers, days, roles = (np.load(cache/(name+'.npy'), allow_pickle=False)
                                       for name in ('physical_ids', 'rx', 'day', 'roles'))
        all_ids = np.load(source/'physical_ids.npy', allow_pickle=False)
        lookup = {key: pos for pos, key in enumerate(all_ids.tolist())}
        position = np.asarray([lookup[key] for key in ids.tolist()])
        true_rx, true_day = (np.load(source/(name+'.npy'), allow_pickle=False)[position]
                              for name in ('rx_i', 'day_i'))
        if (roles.shape != ids.shape or not np.all(roles == 'V')
                or not np.array_equal(receivers, true_rx) or not np.array_equal(days, true_day)
                or set(zip(receivers, days)) != {(int(r), d) for r in names for d in (1, 2, 3)}
                or any(np.sum((receivers == int(r)) & (days == d)) != 120 for r in names for d in (1, 2, 3))):
            raise ValueError('The registered WiSig source V receiver and date order differs')
        receivers = receivers.astype(str)
    if (len(set(ids.tolist())) != len(ids) or receivers.shape != ids.shape or days.shape != ids.shape):
        raise ValueError('Source V metadata must contain unique aligned physical IDs')
    selected = receiver_rows(receivers, names, PER_RECEIVER[dataset], SEEDS[dataset])
    return dict(status='FIXED_BEFORE_PREDICTION', scope='source_V', dataset=dataset, seed=SEEDS[dataset],
                rows=selected.tolist(), physical_ids=ids[selected].tolist(), receivers=receivers[selected].tolist(),
                days=days[selected].tolist(), historical_source_exposure=True)


def lora_channel(job):
    from experiments.pamf_lora_main.w24_native_full_channel import native_full_view

    view, receiver, index, packet, namespace = job
    return native_full_view(packet, view, receiver, index, namespace, fast=True)


def bind(rt):
    import torch

    project, dataset = Path(rt['project']), rt['dataset']
    if dataset == 'wisig':
        # Bind only the frozen deployment package before resolving the candidate's source code.
        deployment = Path(rt['frozen_sources']['G'])/'experiments'
        package = import_module('experiments')
        package.__path__ = [str(deployment), *package.__path__]
        for name in ('engine', 'runtime'):
            module = import_module(f'experiments.pamf_stage2_inference.{name}')
            if not Path(module.__file__).resolve().is_relative_to(deployment.resolve()):
                raise ValueError('Expected the frozen Graph-RR deployment package')

    from experiments.pamf_lora_main import dura_real_gain_practical_flow_run as flow
    from experiments.pamf_lora_main.dura_real_gain_practical_flow import PracticalFlowRecovery
    from experiments.pamf_restoration.models import complex_iq, pair

    base = flow.base
    candidate_root = project/'runs'/flow.RUNS[dataset]
    proof = read(candidate_root/'fit.json')
    ckpt = torch.load(candidate_root/'model.pt', map_location=base.DEVICE, weights_only=True)
    if ckpt['proof'] != proof or any(proof.get(k) != v for k, v in flow.archived_contract(dataset).items()):
        raise ValueError('Exact archived source-only candidate required')
    original, source_u, ids, parent, reader = base.bind_source(rt)
    model = PracticalFlowRecovery(parent, proof['source_anchor']).to(base.DEVICE).eval().requires_grad_(False)
    model.load_state_dict(ckpt['model'], strict=True)
    source, _ = locations(project, dataset)
    if dataset == 'lora':
        from experiments.pamf_lora_main import w24_native_training as native
        from experiments.pamf_lora_main.full_packet_views import source_contract
        from experiments.pamf_lora_main.w24_residual_pilot import r69_baseline, restore_r69

        contract = source_contract(source)
        dura = r69_baseline(dict(rt, source_root=str(source)), contract, base.DEVICE)
        gain = native.task_model(None, base.DEVICE)
        gain.core.innovation = native.spectral_innovation('frequency_inphase_native', base.DEVICE)
        native.load_stage(project/'runs'/LORA_GAIN, 'frequency_inphase_native', contract, gain.core, base.DEVICE)
        gain.eval().requires_grad_(False)

        def controls(raw, iq):
            value, _ = restore_r69(raw, *dura, base.DEVICE)
            return original.joint.as_complex(value), gain(iq)
    else:
        from experiments.pamf_lora_main.dura_real_gain_fit import wisig_real_prior
        from experiments.pamf_lora_main.dura_real_gain_screen import load_gain, packet_scale
        from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura
        from experiments.pamf_lora_main.dura_real_gain_wisig_source_groups_target import PARENT

        dura = load_dura(project)
        packet = wisig_real_prior(project)
        gain = load_gain(project/'runs'/PARENT, 'wisig', real=True)

        def controls(raw, iq):
            restored, = dura(pair(iq))
            scale = packet_scale(iq)
            observed, estimate, unit = packet(iq/scale)
            real_gain = ((estimate + gain(observed, estimate))*unit).flatten(-2)*scale
            return complex_iq(restored), real_gain

    @torch.no_grad()
    def classify(raw):
        iq = original.joint.as_complex(raw)
        candidate, _, anchor, _ = base.native_parts(model, iq, dataset, routing=flow.detail.ROUTING)
        dura_iq, gain_iq = controls(raw, iq)
        waves = (candidate, iq, dura_iq, gain_iq, anchor)
        outputs = []
        for wave in waves:
            logits = reader(wave)
            if logits.shape != (len(iq), 10 if dataset == 'lora' else 6) or not bool(logits.isfinite().all()):
                raise ValueError('Expected finite frozen native default-head logits')
            outputs.append(np.from_dlpack(logits.argmax(1).to(torch.int16).cpu()))
        return np.stack(outputs)

    return classify, np.stack([source_u[int(i)] for i in ids[:2]]), flow.RUNS[dataset]


def source_batches(rt, fixed, view):
    dataset = rt['dataset']
    source, cache = locations(Path(rt['project']), dataset)
    batch = BATCH[dataset]
    rows = np.asarray(fixed['rows'], dtype=np.int64)
    if dataset == 'wisig':
        waves = np.load(cache/(view+'.npy'), mmap_mode='r', allow_pickle=False)
        if waves.shape != (1800, 2, 256) or waves.dtype != np.float32:
            raise ValueError('Expected registered native WiSig validation input')
        for i in range(0, len(rows), batch):
            yield waves[rows[i:i+batch]]
        return

    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import _select_channel_code
    from experiments.pamf_lora_main.full_packet_views import native, source_contract
    from experiments.pamf_lora_main.w24_native_residual_source import WAVEFORM_NAMESPACE

    waves = native(source, 'V', source_contract(source)['counts']['V'])
    if view == 'clean':
        for i in range(0, len(rows), batch):
            yield waves[rows[i:i+batch]]
        return
    context = multiprocessing.get_context('spawn')
    sys.path.insert(0, str(Path(rt['release_root']).resolve()))
    code = Path(rt['release_root'])/'code'
    with ProcessPoolExecutor(max_workers=4, mp_context=context,
                             initializer=_select_channel_code, initargs=(code,)) as pool:
        for i in range(0, len(rows), 64):
            jobs = [(view, rx, int(row), waves[row], WAVEFORM_NAMESPACE)
                    for row, rx in zip(rows[i:i+64], fixed['receivers'][i:i+64], strict=True)]
            received = np.stack(list(pool.map(lora_channel, jobs, chunksize=4)))
            for j in range(0, len(received), batch):
                yield received[j:j+batch]


def predict(rt):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy

    numerical_policy()
    root = Path(rt['run_root'])
    fixed = read(root/'panel.json')
    if fixed != panel(rt):
        raise ValueError('Source V physical rows differ from the fixed panel')
    classify, smoke_data, candidate = bind(rt)
    if classify(smoke_data).shape != (len(MODES), 2):
        raise RuntimeError('Real-checkpoint source U smoke failed')
    print('REAL_SOURCE_NO_QUERY_SMOKE_PASS', rt['dataset'], flush=True)
    outputs = {}
    for view in VIEWS:
        predictions = []
        count = 0
        for received in source_batches(rt, fixed, view):
            predictions.append(classify(received))
            count += len(received)
            if count % (BATCH[rt['dataset']]*10) == 0:
                print('SOURCE_V_RX_PROGRESS', rt['dataset'], view, count, flush=True)
        outputs[view] = np.concatenate(predictions, axis=1)
        print('SOURCE_V_RX_PREDICTED', rt['dataset'], view, count, flush=True)
    n = len(fixed['rows'])
    if any(x.shape != (len(MODES), n) for x in outputs.values()):
        raise ValueError('Source V native prediction matrix is incomplete')
    with (root/'source-predictions.npz').open('xb') as stream:
        np.savez(stream, physical_ids=np.asarray(fixed['physical_ids']), **outputs)
    write(root/'source-predictions-frozen.json',
          dict(status='PREDICTIONS_FROZEN', dataset=rt['dataset'], scope='source_V', candidate=candidate,
               count=n, modes=list(MODES), views=list(VIEWS), source_truth_reads=0, target_reads=0))


def summarize(outputs, labels, seed):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import paired

    result = {}
    for view, outputs_view in outputs.items():
        reference = outputs_view[0]
        stats = {}
        for name, predictions in zip(MODES[1:], outputs_view[1:], strict=True):
            stat = paired(reference, predictions, labels, seed)
            del stat['passes']
            stats[name] = stat
        hits = (outputs_view == labels).sum(1)
        result[view] = dict(correct=dict(zip(MODES, hits.tolist(), strict=True)), candidate_minus=stats)
    return dict(count=len(labels), views=result)


def score(rt):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Run independent source truth scoring on CPU')
    dataset, root = rt['dataset'], Path(rt['run_root'])
    mark = read(root/'source-predictions-frozen.json')
    fixed = read(root/'panel.json')
    n = PER_RECEIVER[dataset]*len(RX[dataset])
    if (read(root/'state.json')['status'] != 'PREDICTIONS_FROZEN' or fixed != panel(rt)
            or (mark['status'], mark['dataset'], mark['scope'], mark['count'], mark['views'], mark['modes'],
                mark['source_truth_reads'], mark['target_reads']) !=
            ('PREDICTIONS_FROZEN', dataset, 'source_V', n, list(VIEWS), list(MODES), 0, 0)):
        raise ValueError('Freeze the exact source V matrix before accessing source truth')
    with np.load(root/'source-predictions.npz', allow_pickle=False) as saved:
        ids = saved['physical_ids'].tolist()
        outputs = {v: saved[v].copy() for v in VIEWS}
    classes = 10 if dataset == 'lora' else 6
    if (ids != fixed['physical_ids'] or len(set(ids)) != n
            or any(x.shape != (len(MODES), n) or x.dtype != np.int16 or ((x < 0) | (x >= classes)).any()
                   for x in outputs.values())):
        raise ValueError('Incomplete same-packet source V predictions')
    source, _ = locations(Path(rt['project']), dataset)
    if dataset == 'lora':
        with np.load(source/'V_metadata.npz', allow_pickle=False) as metadata:
            lookup = dict(zip(metadata['ids'].tolist(), metadata['y'].tolist(), strict=True))
    else:
        lookup = dict(zip(np.load(source/'physical_ids.npy', allow_pickle=False).tolist(),
                          np.load(source/'labels.npy', allow_pickle=False).tolist(), strict=True))
    labels = np.asarray([lookup[key] for key in ids], dtype=np.int64)
    if ((labels < 0) | (labels >= classes)).any():
        raise ValueError('Source truth does not use the registered classifier indices')
    rx = np.asarray(fixed['receivers'])
    seed = SEEDS[dataset]
    by_receiver = {}
    for name in RX[dataset]:
        mask = rx == name
        by_receiver[name] = summarize({v: x[:, mask] for v, x in outputs.items()}, labels[mask], seed)
    write(root/'source-score.json', dict(status='SOURCE_V_SCORED', truth_last=True, target_reads=0,
          dataset=dataset, candidate=mark['candidate'], views=list(VIEWS), modes=list(MODES),
          all=summarize(outputs, labels, seed), by_receiver=by_receiver))


def publish(args):
    from experiments.pamf_lora_main import dura_real_gain_practical_flow_run as flow
    from experiments.pamf_lora_main.publish import release, release_commit
    from experiments.pamf_lora_main.w24_residual_pilot import R69_GATE, R69_TRAIN
    from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import R69_RELEASE, R69_RUN
    from experiments.pamf_lora_main.dura_real_gain_wisig_source_groups_target import PARENT

    dataset = args.dataset
    context = read(args.context)
    rt = {key: context[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    anchor = runs/flow.RUNS[dataset]
    external = [anchor/'fit.json', anchor/'model.pt', runs/flow.base.PARENT/dataset,
                releases/f'{flow.base.FORMAL_PARENT}-release']
    if dataset == 'lora':
        external.extend((runs/LORA_GAIN, runs/R69_TRAIN, runs/R69_GATE))
    else:
        external.extend((project/WISIG_TRUTH, runs/WISIG_CACHE/'cache'/'validation_full',
                         runs/R69_RUN, releases/R69_RELEASE, runs/PARENT))
    run = RUNS[dataset]
    rt.update(dataset=dataset, run_id=run, runner=__spec__.name, code_commit=release_commit(args.repo),
              release_root=str(releases/f'{run}-release'), run_root=str(runs/run),
              external_releases=list(map(str, external)))
    release(args.repo, args.output, rt, args.ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'predict', 'score'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    pub = sub.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+name, required=True, type=Path)
    pub.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        publish(args)
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected source V receiver audit run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=GPUS[dataset],
                   minimum_free_mib=MINIMUM_FREE_MIB[dataset], stages=('predict',))
    elif args.action == 'predict':
        predict(rt)
    else:
        score(rt)


if __name__ == '__main__':
    main()
