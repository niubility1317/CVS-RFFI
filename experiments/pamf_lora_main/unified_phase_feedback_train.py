"""Paired source training, target prediction and independent scoring for phase feedback."""

import argparse
from collections import Counter
from contextlib import contextmanager
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_scratch_train as source
from experiments.pamf_lora_main import shared_scratch_formal as prediction
from experiments.pamf_lora_main import shared_scratch_score_dispatch as score_dispatch
from experiments.pamf_lora_main import shared_scratch_formal_score as scoring
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, WISIG_PARENT, as_complex
from experiments.pamf_lora_main.shared_r17_replacement_train import r17_teacher
from experiments.pamf_lora_main.unified_phase_feedback_model import UnifiedPhaseFeedback
from experiments.pamf_lora_main.w24_native_dura import source_pair


MODULE = 'experiments.pamf_lora_main.unified_phase_feedback_train'
SEED = 2026113057
STAGES = ('anchor', 'physical', 'joint')
STAGE_STEPS = 3000
BATCH = {'lora': 2, 'wisig': 16}
MIN_FREE_MIB = 8192
VARIANTS = ('feedback', 'terminal')
PHASES = ('train', 'formal', 'score')
EXPERTS = {'lora': 'LoRa source native R17', 'wisig': 'WiSig source-selected R17'}


def run_id(variant, phase):
    if variant not in VARIANTS or phase not in PHASES:
        raise ValueError('Expected a registered variant and phase')
    return f'20261130-phase1-unified-phase-{variant}-{phase}-s{SEED}-r01'


def validate_runtime(rt):
    if rt['run_id'] != run_id(rt['variant'], rt['phase']):
        raise ValueError('Runtime run identity differs from the registered phase')
    gpus = rt['gpus']
    if set(gpus) != set(BATCH) or len(set(gpus.values())) != len(BATCH):
        raise ValueError('Assign a distinct physical GPU to each dataset')
    if any(type(gpu) is not int or not 0 <= gpu < 8 for gpu in gpus.values()):
        raise ValueError('Expected N607 physical GPUs 0–7')


def set_stage(model, stage):
    model.zero_grad(set_to_none=True)
    model.requires_grad_(stage == 'joint')
    if stage == 'anchor':
        model.coarse.requires_grad_(True)
    elif stage == 'physical':
        model.estimator.requires_grad_(True)
        model.priors.requires_grad_(True)
    elif stage != 'joint':
        raise ValueError('Unknown training stage')


def squared_error(signal, target, power):
    return ((signal - target).abs().square().mean(-1) / power).mean()


def waveform_teacher(rt, dataset):
    if dataset == 'wisig':
        return r17_teacher(rt, dataset)
    if dataset != 'lora':
        raise ValueError('Expected a registered teacher dataset')
    from experiments.pamf_lora_main import w24_joint_pamf as joint
    from experiments.pamf_lora_main import w24_native_training as native

    project = Path(rt['project'])
    inputs = read(project / 'runs' / source.LORA_GAIN / 'frequency_inphase_native' / 'fit-inputs.json')
    if Path(inputs['project']) != project:
        raise ValueError('Wrong LoRa source project')
    contract = joint.source_contract(Path(inputs['source_root']))
    return native.dura_model(project / 'runs' / LORA_ACTION, contract, DEVICE).eval().requires_grad_(False)


def training_loss(model, stage, expert, clean, observed):
    """Train against source waveforms, including both branch outputs at the joint stage."""
    with torch.no_grad():
        reference = expert(observed)
        power = clean.abs().square().mean(-1).clamp_min(1e-8)

    branch_loss = 0.
    if stage == 'anchor':
        output, preserved = model.anchor_only(observed), model.anchor_only(clean)
    elif stage == 'physical':
        output = model(observed, return_branches=True)[2]
        preserved = model(clean, return_branches=True)[2]
    elif stage == 'joint':
        output, anchor, physical = model(observed, return_branches=True)
        preserved, clean_anchor, clean_physical = model(clean, return_branches=True)
        branch_loss = (.5 * (squared_error(anchor, clean, power)
                             + squared_error(physical, clean, power))
                       + .125 * (squared_error(anchor, reference, power)
                                 + squared_error(physical, reference, power))
                       + .25 * (squared_error(clean_anchor, clean, power)
                                + squared_error(clean_physical, clean, power)))
    else:
        raise ValueError('Unknown training stage')

    return (squared_error(output, clean, power) + .25 * squared_error(output, reference, power)
            + 1.5 * squared_error(preserved, clean, power) + branch_loss)


def write_atomic(path, value):
    """Expose readiness only once the complete JSON is readable."""
    pending = path.with_name('.' + path.name + '.tmp')
    write(pending, value, exclusive=False)
    pending.replace(path)


def train_worker(rt, dataset):
    source_iq, ids = source.source_data(rt, dataset)
    expert = waveform_teacher(rt, dataset)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    generator = torch.Generator(device=DEVICE).manual_seed(SEED + 1)
    rng = np.random.default_rng(SEED + 2)
    feedback = rt['variant'] == 'feedback'
    model = UnifiedPhaseFeedback(feedback=feedback).to(DEVICE).train()
    started = time.monotonic()
    for stage in STAGES:
        set_stage(model, stage)
        trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer = torch.optim.AdamW(trainable, lr=3e-4, weight_decay=1e-4)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STAGE_STEPS, eta_min=3e-5)
        for step in range(1, STAGE_STEPS + 1):
            raw = as_complex(source_iq[rng.choice(ids, BATCH[dataset], replace=False)])
            clean, observed = source_pair(raw, generator)[:2]
            optimizer.zero_grad(set_to_none=True)
            loss = training_loss(model, stage, expert, clean, observed)
            if not bool(loss.isfinite()):
                raise FloatingPointError('Nonfinite source training loss')
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable, 1., error_if_nonfinite=True)
            if step == 1 and not bool(norm > 0):
                raise FloatingPointError(f'{stage} requires a nonzero source gradient')
            if stage == 'anchor' and step == 1:
                print('UNIFIED_PHASE_REAL_CHECKPOINT_SOURCE_SMOKE', dataset, 'PASS', flush=True)
            optimizer.step()
            schedule.step()
            if step == 1 or step % 50 == 0:
                print('UNIFIED_PHASE_TRAIN', dataset, stage, step, float(loss.detach()), float(norm), flush=True)
    torch.cuda.synchronize()
    folder = Path(rt['run_root']) / dataset
    steps = len(STAGES) * STAGE_STEPS
    proof = dict(
        status='SOURCE_FROZEN', run_id=rt['run_id'], code_commit=rt['code_commit'],
        dataset=dataset, seed=SEED, steps=steps, stage_steps=STAGE_STEPS, stages=list(STAGES),
        batch=BATCH[dataset], source_u_count=len(ids), source_u_exposures=steps * BATCH[dataset],
        architecture=UnifiedPhaseFeedback.__name__, feedback=feedback,
        F_reads=0, pseudo_labels=False, restoration_teacher=EXPERTS[dataset],
        initialization='random_restorer_no_restoration_checkpoint', TX_reads=0, V_reads=0,
        target_reads=0, exact_channel_supervision=False, parameters=sum(p.numel() for p in model.parameters()),
        seconds=time.monotonic() - started, peak_cuda_bytes=torch.cuda.max_memory_allocated(),
    )
    with (folder / 'model.pt').open('xb') as stream:
        torch.save(dict(model=model.state_dict(), proof=proof), stream)
    write_atomic(folder / 'fit.json', proof)


def load_frozen_model(project, dataset, variant, code_commit):
    parent = run_id(variant, 'train')
    folder = project / 'runs' / parent / dataset
    proof = read(folder / 'fit.json')
    expected = dict(
        status='SOURCE_FROZEN', run_id=parent, code_commit=code_commit, dataset=dataset,
        seed=SEED, steps=len(STAGES) * STAGE_STEPS, stage_steps=STAGE_STEPS, stages=list(STAGES),
        batch=BATCH[dataset], architecture=UnifiedPhaseFeedback.__name__,
        feedback=variant == 'feedback', F_reads=0, pseudo_labels=False, restoration_teacher=EXPERTS[dataset],
        initialization='random_restorer_no_restoration_checkpoint',
        TX_reads=0, V_reads=0, target_reads=0, exact_channel_supervision=False,
    )
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('Expected the exact dataset, source provenance and feedback arm')
    checkpoint = torch.load(folder / 'model.pt', map_location=DEVICE, weights_only=True)
    if checkpoint['proof'] != proof:
        raise ValueError('Checkpoint does not match the frozen source training result')
    model = UnifiedPhaseFeedback(feedback=expected['feedback']).to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model


@contextmanager
def prediction_scope(variant, code_commit=None):
    old = prediction.RUN, source.RUN, prediction.load_candidate
    prediction.RUN = run_id(variant, 'formal')
    source.RUN = run_id(variant, 'train')
    if code_commit is not None:
        prediction.load_candidate = lambda project, dataset: load_frozen_model(
            project, dataset, variant, code_commit)
    try:
        yield
    finally:
        prediction.RUN, source.RUN, prediction.load_candidate = old


def eligible_gpus():
    devices = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits'],
        text=True, timeout=15,
    )
    processes = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'],
        text=True, timeout=15,
    )
    counts = Counter(line.split(',')[0].strip() for line in processes.splitlines() if ',' in line)
    available = set()
    for line in devices.splitlines():
        index, uuid, memory = (value.strip() for value in line.split(','))
        if int(memory) >= MIN_FREE_MIB and counts[uuid] < 2:
            available.add(int(index))
    return available


def start_worker(root, runtime, dataset, gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
    with (root / f'{dataset}-worker.log').open('x', encoding='utf-8') as log:
        return subprocess.Popen([sys.executable, '-u', '-m', MODULE, 'worker', str(runtime), dataset],
                                env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)


def dispatch_workers(runtime, rt):
    root, project = Path(rt['run_root']), Path(rt['project'])
    training = rt['phase'] == 'train'
    train = project / 'runs' / run_id(rt['variant'], 'train')
    root.mkdir(exist_ok=False)
    if training:
        for dataset in BATCH:
            (root / dataset).mkdir()
    waiting, jobs, failures, done = set(BATCH), {}, {}, set()

    def state(status):
        write_atomic(root / 'state.json', dict(status=status, waiting=sorted(waiting), done=sorted(done),
            workers={key: job.pid for key, job in jobs.items()}, failures=failures, gpus=rt['gpus'],
            target_truth_read=False))

    try:
        state('WAIT_REGISTERED_GPUS' if training else 'WAIT_SOURCE_OR_GPU')
        while waiting or jobs:
            for dataset, job in list(jobs.items()):
                code = job.poll()
                if code is not None:
                    if code:
                        failures[dataset] = code
                    else:
                        done.add(dataset)
                    del jobs[dataset]
            if not waiting and not jobs:
                break
            available = eligible_gpus() if waiting else set()
            train_state = train / 'state.json'
            source_state = read(train_state) if not training and train_state.is_file() else {}
            for dataset in sorted(waiting):
                if not training and (dataset not in source_state.get('done', ())
                                     or not (train / dataset / 'fit.json').is_file()):
                    if source_state.get('status') in ('SOURCE_FROZEN', 'FAILED'):
                        failures[dataset] = 'Missing frozen source checkpoint'
                        waiting.remove(dataset)
                    continue
                gpu = rt['gpus'][dataset]
                if gpu in available:
                    jobs[dataset] = start_worker(root, runtime, dataset, gpu)
                    waiting.remove(dataset)
            state(('SOURCE_TRAINING' if training else 'CANDIDATE_PREDICTING') if jobs else
                  ('WAIT_REGISTERED_GPUS' if training else 'WAIT_SOURCE_OR_GPU'))
            if waiting or jobs:
                time.sleep(10)

        if failures:
            raise RuntimeError(f'{rt["phase"]} rows failed: {failures}')
        if training:
            state('SOURCE_FROZEN')
        else:
            prediction.assemble(root, project)
            write_atomic(root / 'state.json', dict(status='ALL_FORMAL_PREDICTIONS_FROZEN',
                target_truth_read=False, datasets=list(BATCH), views=list(prediction.formal.VIEWS),
                controls_from=prediction.BASELINE))
    except Exception as error:
        write_atomic(root / 'state.json', dict(status='FAILED', error=str(error), failures=failures,
            waiting=sorted(waiting), done=sorted(done), gpus=rt['gpus'],
            workers={key: job.pid for key, job in jobs.items()}, target_truth_read=False))
        raise


def dispatch(runtime):
    rt = read(runtime)
    validate_runtime(rt)
    with prediction_scope(rt['variant'], rt['code_commit']):
        if rt['phase'] == 'score':
            formal_state = Path(rt['project']) / 'runs' / prediction.RUN / 'state.json'
            # The formal controller can still be importing dependencies when this release starts.
            deadline = time.monotonic() + 120
            while not formal_state.is_file() and time.monotonic() < deadline:
                time.sleep(2)
            score_dispatch.dispatch(runtime)
        else:
            dispatch_workers(runtime, rt)


def worker(runtime, dataset):
    rt = read(runtime)
    validate_runtime(rt)
    if rt['phase'] == 'train':
        train_worker(rt, dataset)
    elif rt['phase'] == 'formal':
        with prediction_scope(rt['variant'], rt['code_commit']):
            prediction.worker(runtime, dataset)
    else:
        raise ValueError('Expected a train or prediction worker')


def publish(repo, output, context, ssh_config, variant, phase, gpu_lora, gpu_wisig):
    from experiments.pamf_lora_main.publish import release, release_commit

    context = read(context)
    project = PurePosixPath(context['project'])
    runs, releases = project / 'runs', project / 'releases'
    exposure = project / 'local_artifacts' / 'shared_exposed_complementarity_20261129' / 'formal_exposure.json'
    commit = release_commit(repo)
    for selected in PHASES if phase == 'all' else (phase,):
        run = run_id(variant, selected)
        rt = {key: context[key] for key in ('project', 'python', 'frozen_sources')}
        rt.update(run_id=run, phase=selected, variant=variant, runner=MODULE, code_commit=commit,
                  release_root=str(releases / (run + '-release')), run_root=str(runs / run),
                  gpus={'lora': gpu_lora, 'wisig': gpu_wisig}, cpu_workers=4)
        validate_runtime(rt)
        if selected == 'train':
            deps = [runs / source.LORA_GAIN, runs / LORA_ACTION, runs / source.WISIG_CACHE,
                    runs / WISIG_PARENT, releases / source.REFERENCE]
        elif selected == 'formal':
            deps = [releases / (run_id(variant, 'train') + '-release'), runs / prediction.BASELINE,
                    releases / '20261122-phase1-lora-full-aligned-data-r01-release' / 'data' / 'target',
                    runs / '20261123-phase1-wisig-r69-paired-main-m6-r01']
        else:
            rt.update(exposure_file=str(exposure), scorer_module=MODULE)
            deps = [releases / (run_id(variant, 'formal') + '-release'), exposure]
        rt['external_releases'] = list(map(str, deps))
        release(repo, output / selected, rt, ssh_config,
                archive_extras=('tools/r17_activation_factorization.py',))


def watch_local(variant, ssh_config, prediction_remote, local_root, dataset, exposure_file):
    if PurePosixPath(prediction_remote).name != run_id(variant, 'formal'):
        raise ValueError('Expected the registered remote prediction root for this arm')
    with prediction_scope(variant):
        score_dispatch.watch_local(ssh_config, prediction_remote, local_root, dataset, exposure_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    launch = actions.add_parser('worker')
    launch.add_argument('runtime', type=Path)
    launch.add_argument('dataset', choices=tuple(BATCH))
    pub = actions.add_parser('publish')
    local = actions.add_parser('watch-local')
    for action in (pub, local):
        action.add_argument('--variant', required=True, choices=VARIANTS)
        action.add_argument('--ssh-config', required=True, type=Path)
    for field in ('repo', 'output', 'context'):
        pub.add_argument('--' + field, type=Path, required=True)
    pub.add_argument('--phase', choices=(*PHASES, 'all'), required=True)
    for dataset in BATCH:
        pub.add_argument('--gpu-' + dataset, type=int, required=True)
    for field in ('local-root', 'dataset', 'exposure-file'):
        local.add_argument('--' + field, type=Path, required=True)
    local.add_argument('--prediction-remote', required=True)
    truth = actions.add_parser('wisig')
    for field in ('root', 'project', 'exposure-file', 'output'):
        truth.add_argument('--' + field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'wisig':
        variants = [variant for variant in VARIANTS if args['root'].name == run_id(variant, 'formal')]
        if len(variants) != 1:
            raise ValueError('WiSig scorer requires a registered prediction root')
        with prediction_scope(variants[0]):
            scoring.score('wisig', **args)
    else:
        {'dispatch': dispatch, 'worker': worker, 'publish': publish, 'watch-local': watch_local}[action](**args)


if __name__ == '__main__':
    main()
