"""Train the user-selected classwise MAP longer, then evaluate both native matrices."""

import argparse
from functools import partial
import os
from pathlib import Path, PurePosixPath
import subprocess
from time import monotonic, sleep

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_jointfailure_formal as formal
from experiments.pamf_lora_main import shared_jointfailure_retrain_formal as rows
from experiments.pamf_lora_main import unified_classwise_distillation as fitted
from experiments.pamf_lora_main import unified_corrective_map as wave
from experiments.pamf_lora_main import unified_guarded_map as guarded
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
from experiments.pamf_lora_main.shared_scratch_train import REFERENCE
from experiments.pamf_restoration.models import pair, complex_iq


RUN = f'20261202-phase1-unified-classwise-long-formal-s{wave.SEED}-r01'
SCORE = f'20261202-phase1-unified-classwise-long-formal-score-s{wave.SEED}-r01'
MODULE = 'experiments.pamf_lora_main.unified_classwise_formal'
EARLIER = f'20261201-phase1-unified-local-phase-map-s{wave.SEED}-r01'
EARLIER_MODULE = 'experiments.pamf_lora_main.unified_local_phase_map'
STEPS, PROBE_COUNT, PROBE_SEED = 4800, 256, 2026120207
PROBE_STEPS = (1200, 2400, 3600, 4800)
MIN_FREE_MIB, MAX_CONTEXTS = 8192, 2
GPU_ORDER = (7, 3, 5, 2, 6, 1, 0, 4)


def shards():
    receivers = rows.registered_receivers()
    return dict(
        wisig_cross_both=dict(dataset='wisig', members=['cross_both']),
        lora_a=dict(dataset='lora', members=list(receivers[:8])),
        wisig_cross_rx=dict(dataset='wisig', members=['cross_rx']),
        lora_b=dict(dataset='lora', members=list(receivers[8:])),
    )


def jobs():
    training = {f'fit_{dataset}':dict(dataset=dataset,phase='fit') for dataset in base.ROWS}
    return {**training, **{row:dict(spec,phase='predict') for row,spec in shards().items()}}


def runtime_from(path):
    rt = read(path)
    if (rt.get('run_id')!=RUN or Path(rt['run_root'])!=Path(rt['project'])/'runs'/RUN
            or rt.get('source_steps')!=STEPS or rt.get('source_run')!=RUN or not rt.get('code_commit')):
        raise ValueError('Expected immutable classwise formal release and exact source identity')
    return rt


def training_proof(dataset, *, commit):
    return dict(fitted.fixed_proof(dataset),run_id=RUN,steps=STEPS,code_commit=commit,
                target_panel_seed=None, source_probe_count=PROBE_COUNT,source_probe_seed=PROBE_SEED,
                source_probe_steps=list(PROBE_STEPS),source_probe_checkpoint_selection=False,
                source_probe_teacher_forward_samples=(3+2*len(PROBE_STEPS))*PROBE_COUNT)


def validate_frozen_source(rt):
    root = Path(rt['run_root'])
    for dataset in base.ROWS:
        folder = root/'source'/dataset
        wave.check_fields(read(folder/'fit.json'),training_proof(dataset,commit=rt['code_commit']),
                          'Expected both independent fixed 4800-step classwise source fits')
        if not (folder/'gain.pt').is_file():
            raise ValueError('Expected the registered classwise checkpoint for each dataset')


def available_from_inventory(gpus, contexts, busy):
    processes = {}
    for line in contexts:
        if not line.strip():
            continue
        uuid, pid = (word.strip() for word in line.split(','))
        processes.setdefault(uuid, set()).add(int(pid))
    available = []
    for line in gpus:
        number, uuid, memory = (word.strip() for word in line.split(','))
        device = int(number)
        if (device not in busy and int(memory)>=MIN_FREE_MIB
                and len(processes.get(uuid, ()))<MAX_CONTEXTS):
            available.append(device)
    return [gpu for gpu in GPU_ORDER if gpu in available]


def eligible_gpus(busy):
    def query(kind, fields):
        return subprocess.check_output(['nvidia-smi',f'--query-{kind}={fields}',
                                        '--format=csv,noheader,nounits'],text=True).splitlines()

    return available_from_inventory(query('gpu', 'index,uuid,memory.free'),
                                    query('compute-apps','gpu_uuid,pid'), busy)


def replace_state(path, value):
    staged = path.with_suffix('.tmp.json')
    write(staged,value,exclusive=False)
    staged.replace(path)


def earlier_healthy_gpu(project):
    release = project/'releases'/f'{EARLIER}-release'
    try:
        submitted = read(release/'submit.json')
        pid = submitted['pid']
        cmdline = (Path('/proc')/str(pid)/'cmdline').read_bytes().split(b'\0')
    except FileNotFoundError:
        return set()
    if EARLIER_MODULE.encode() in cmdline and str(release/'runtime.json').encode() in cmdline:
        return {7}
    return set()


@torch.no_grad()
def prepare_source_probe(rt, dataset, packets, ids, trained, reader, prepare, restore):
    available = np.setdiff1d(ids,trained)
    simulate = wave.dualview.inline.native.source_views
    clean, received, quiet, positions = simulate(packets,available,dataset,count=PROBE_COUNT,seed=PROBE_SEED)
    if (len(positions)!=PROBE_COUNT or len(np.unique(positions))!=PROBE_COUNT
            or np.intersect1d(positions,trained).size):
        raise ValueError('Expected a fixed U-only probe disjoint from training positions')
    device = torch.device(wave.DEVICE)
    batches = []
    for begin in range(0,PROBE_COUNT,base.ROWS[dataset][2]):
        part = slice(begin,begin+base.ROWS[dataset][2])
        clean_iq, impaired_iq = as_complex(clean[part]), as_complex(received[part])
        confidence, label = reader(clean_iq).softmax(-1).max(-1)
        known = confidence>=.95
        impaired = known & ~torch.tensor(quiet[part].tolist(),dtype=torch.bool,device=device)
        clean_encoded, impaired_encoded = prepare(clean_iq), prepare(impaired_iq)
        clean_hits = reader(clean_encoded[0]).argmax(-1)==label
        impaired_hits = reader(impaired_encoded[0]).argmax(-1)==label
        batches.append((label,known,impaired,clean_encoded,clean_hits,impaired_encoded,impaired_hits))
    path = Path(rt['run_root'])/f'{dataset}-source-probe.json'
    history = []

    @torch.no_grad()
    def check(step):
        if step not in PROBE_STEPS:
            return
        totals = torch.zeros((2,4),dtype=torch.int64,device=device)
        for label,known,impaired,clean_terms,clean_hits,impaired_terms,impaired_hits in batches:
            for index,(mask,encoded,anchor) in enumerate(((known,clean_terms,clean_hits),
                                                          (impaired,impaired_terms,impaired_hits))):
                result = reader(restore(*encoded)).argmax(-1)==label
                totals[index] += torch.stack((mask.sum(),(result & mask).sum(),
                    (result & ~anchor & mask).sum(),(~result & anchor & mask).sum()))
        fingers = ('accepted','correct','repairs','harms')
        stats = {name:dict(zip(fingers,values,strict=True))
                 for name,values in zip(('clean','impaired'),totals.tolist(),strict=True)}
        history.append(dict(step=step,**stats))
        replace_state(path,dict(dataset=dataset,status='DIAGNOSTIC_ONLY',positions=positions.tolist(),
                                truth_reads=0,used_for_selection=False,history=history))
        print('CLASSWISE_FIXED_SOURCE_PROBE',dataset,step,stats,flush=True)

    return check


def fit_source(rt, dataset):
    proof_factory = partial(training_proof,commit=rt['code_commit'])
    wave.dualview.fit(rt,dataset,binder=wave.bind,encoder=wave.encode,proof_factory=proof_factory,
                      pair_policy=wave.correctable.pair_policy,decision_objective=fitted.source_decision_loss,
                      steps=STEPS,source_probe=prepare_source_probe)
    folder = Path(rt['run_root'])/'source'/dataset
    wave.check_fields(read(folder/'fit.json'),proof_factory(dataset),'Expected the fixed last source checkpoint')
    probe = read(Path(rt['run_root'])/f'{dataset}-source-probe.json')
    if [row['step'] for row in probe['history']]!=list(PROBE_STEPS):
        raise ValueError('Expected the fixed diagnostic step schedule')


@torch.no_grad()
def predict_shard(rt, row, spec):
    root = Path(rt['run_root'])
    validate_frozen_source(rt)
    dataset = spec['dataset']
    folder = root/'source'/dataset
    weights, _ = guarded.saved_state(folder,'gain','fit.json',training_proof(dataset,commit=rt['code_commit']))
    source, ids, reader, _, model, _ = wave.bind(rt, dataset)
    model.load_state_dict(weights, strict=True)
    model.eval().requires_grad_(False)
    paired = dataset=='wisig'

    def restore(raw):
        native = pair(raw) if paired else raw
        output = model(native)
        if output.shape!=native.shape or output.dtype!=native.dtype or not torch.isfinite(output).all():
            raise ValueError('Invalid native classwise output')
        return complex_iq(output) if paired else output

    def decide(samples):
        return rows.frozen_classes(samples,restore,reader)

    sample = source[np.asarray(ids[:2])]
    batch = rows.validated_batch(sample,decide,dataset)
    print('CLASSWISE_FORMAL_REAL_SOURCE_SMOKE',row,dataset,batch,'PASS',flush=True)
    if row in ('lora_a','wisig_cross_both'):
        wave.measure(reader,lambda iq:(restore(iq),),sample,root/f'{dataset}-b1.json')
    if dataset=='lora':
        rows.lora_rows(rt,spec['members'],decide,batch,sample,controls_run=base.CONTROL)
    else:
        rows.wisig_rows(rt,spec['members'],decide,batch,controls_run=base.CONTROL)
    return dict(batch=batch,peak_cuda_bytes=torch.cuda.max_memory_allocated())


def worker(runtime, row):
    rt = runtime_from(runtime)
    root = Path(rt['run_root'])
    spec = read(root/(row+'.json'))
    if (dict(spec,gpu=None)!=dict(jobs()[row],gpu=None)
            or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(spec['gpu'])):
        raise ValueError('Expected exact registered job and assigned GPU')
    numerical_policy()
    if spec['phase']=='fit':
        fit_source(rt,spec['dataset'])
        details = dict(steps=STEPS)
    else:
        details = predict_shard(rt,row,spec)
    write(root/(row+'-complete.json'),dict(spec,status='JOB_FROZEN',truth_read=False,**details))


def independently_score(runtime, rt):
    root = Path(rt['project'])/'runs'/SCORE
    root.mkdir(exist_ok=False)
    replace_state(root/'state.json',dict(status='WISIG_INDEPENDENT_SCORING',prediction_run=RUN,truth_read=False))
    env = dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    try:
        with (root/'wisig-score.log').open('x',encoding='utf-8') as log:
            subprocess.run([rt['python'],'-u','-m',MODULE,'score-wisig',str(runtime)],
                           env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,check=True)
        score = read(root/'wisig'/'scores.json')
        if score.get('status')!='ANALYZED' or score.get('truth_last') is not True or score.get('candidate')!=RUN:
            raise ValueError('Unverified independent WiSig score')
        replace_state(root/'state.json',dict(status='WISIG_INDEPENDENT_SCORE_COMPLETE',prediction_run=RUN,
                                            truth_last=True))
    except Exception as error:
        replace_state(root/'state.json',dict(status='FAILED',error=str(error)))
        raise


def dispatch(runtime):
    rt = runtime_from(runtime)
    root, project = Path(rt['run_root']), Path(rt['project'])
    root.mkdir(exist_ok=False)
    started = monotonic()
    pending, active, assignments, completed, failures = jobs(), {}, {}, {}, {}
    fit_rows = {row for row,spec in pending.items() if spec['phase']=='fit'}
    markers = dict(run_id=RUN,source_run=RUN,source_steps=STEPS,controls_from=base.CONTROL,
                   target_truth_read=False)

    def state(status, **extra):
        replace_state(root/'state.json',dict(markers,status=status,pending=list(pending),
                      completed=list(completed),workers={key:job.pid for key,job in active.items()},
                      gpus={key:assignments[key]['gpu'] for key in active},shards=assignments,
                      failures=failures,**extra))

    try:
        state('VALIDATING_REGISTERED_INPUTS')
        exposure = read(Path(rt['exposure_file']))
        if exposure.get('prediction_run')!=RUN:
            raise ValueError('Expected the registered exposure snapshot')
        prediction_started = None
        controls_checked = False
        while pending or active:
            for row, job in list(active.items()):
                code = job.poll()
                if code is None:
                    continue
                del active[row]
                if code:
                    failures[row] = code
                else:
                    proof = read(root/(row+'-complete.json'))
                    wave.check_fields(proof,dict(assignments[row],status='JOB_FROZEN',truth_read=False),
                                      'Incomplete registered training or prediction job')
                    completed[row] = proof
            if failures and not active:
                raise RuntimeError(f'Formal training or prediction failed: {failures}')
            if not failures and fit_rows<=set(completed) and not controls_checked:
                validate_frozen_source(rt)
                controls = project/'runs'/base.CONTROL
                wave.check_fields(read(controls/'state.json'),dict(status='ALL_FORMAL_PREDICTIONS_FROZEN',
                                  target_truth_read=False),'Expected the fully matched archived controls')
                control_candidate = read(controls/'lora'/'complete.json')['candidate']
                with rows.candidate_key(control_candidate):
                    formal.verify_complete(controls,project)
                for dataset in base.ROWS:
                    (root/dataset).mkdir()
                controls_checked = True
            if pending and not failures:
                busy = {assignments[row]['gpu'] for row in active} | earlier_healthy_gpu(project)
                ready = [row for row in pending if row in fit_rows or controls_checked]
                for row,gpu in zip(ready,eligible_gpus(busy) if ready else ()):
                    spec = dict(pending.pop(row),gpu=gpu)
                    write(root/(row+'.json'),spec)
                    env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',
                               OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
                    with (root/(row+'.log')).open('x',encoding='utf-8') as log:
                        cmd = [rt['python'],'-u','-m',MODULE,'worker',str(runtime),row]
                        active[row] = subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,
                                                       stdout=log,stderr=subprocess.STDOUT)
                    assignments[row] = spec
                    if spec['phase']=='predict' and prediction_started is None:
                        prediction_started = monotonic()
            status = 'WAIT_ELIGIBLE_GPU'
            if active:
                status = 'PREDICTING' if controls_checked else 'TRAINING'
            state(status)
            if pending or active:
                sleep(12)
        rows.complete(root,project,rows.registered_receivers(),candidate=RUN)
        state('ALL_FORMAL_PREDICTIONS_FROZEN',datasets=list(base.ROWS),views=list(formal.VIEWS),
              seconds=monotonic()-started,prediction_seconds=monotonic()-prediction_started)
    except Exception as error:
        state('FAILED',error=str(error))
        raise
    independently_score(runtime,rt)


def score_wisig(runtime):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('Expected independent CPU truth-side process')
    from experiments.pamf_lora_main.shared_jointfailure_formal_score import score_wisig as score

    rt = runtime_from(runtime)
    project = Path(rt['project'])
    with rows.candidate_key(RUN):
        score(Path(rt['run_root']),project,Path(rt['exposure_file']),project/'runs'/SCORE/'wisig')


def watch_local(ssh_config, prediction_remote, local_root, dataset, exposure_file):
    from experiments.pamf_lora_main.shared_jointfailure_score_dispatch import watch_local as watch

    if PurePosixPath(prediction_remote).name!=RUN or read(exposure_file).get('prediction_run')!=RUN:
        raise ValueError('Expected registered formal matrix and archived exposure')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    with rows.candidate_key(RUN):
        watch(ssh_config,prediction_remote,local_root,dataset,exposure_file)


def publish(repo, output, context, ssh_config, metadata):
    from experiments.pamf_lora_main.publish import release, release_commit

    saved = read(context)
    rt = {key:saved[key] for key in ('project','python','frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs,releases = project/'runs',project/'releases'
    release_root = releases/f'{RUN}-release'
    dependencies = (
        runs/wave.PARENT, runs/wave.ANCHOR,
        runs/base.LORA_GAIN, runs/base.LORA_ACTION, runs/base.WISIG_PARENT, runs/base.WISIG_CACHE,
        runs/base.WISIG_PACKET, runs/base.CONTROL, runs/base.TARGET_WISIG, runs/base.WISIG_F,
        releases/REFERENCE, releases/base.TARGET_LORA,
    )
    rt.update(run_id=RUN,runner=MODULE,code_commit=release_commit(repo),
              source_run=RUN,source_steps=STEPS,run_root=str(runs/RUN),
              release_root=str(release_root),exposure_file=str(release_root/'data/target/exposure.json'),
              external_releases=list(map(str,dependencies)))
    release(repo,output,rt,ssh_config,data=metadata,archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action',required=True)
    for name in ('dispatch','worker','score-wisig'):
        action = commands.add_parser(name)
        action.add_argument('runtime',type=Path)
        if name=='worker':
            action.add_argument('row',choices=tuple(jobs()))
    launch = commands.add_parser('publish')
    for option in ('repo','output','context','ssh-config','metadata'):
        launch.add_argument('--'+option,type=Path,required=True)
    local = commands.add_parser('watch-local')
    for option in ('ssh-config','local-root','dataset','exposure-file'):
        local.add_argument('--'+option,type=Path,required=True)
    local.add_argument('--prediction-remote',required=True)
    kwargs = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score-wisig':score_wisig,
     'watch-local':watch_local,'publish':publish}[kwargs.pop('action')](**kwargs)


if __name__=='__main__':
    main()
