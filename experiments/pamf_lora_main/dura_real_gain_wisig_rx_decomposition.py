"""Attribution on already exposed WiSig RX14-7 packets with matching controls."""

import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_paired_run as paired
from experiments.pamf_lora_main import dura_real_gain_phase_average as average
from experiments.pamf_lora_main import dura_real_gain_phase_average_formal as formal
from experiments.pamf_lora_main import dura_real_gain_split_action_run as split_action
from experiments.pamf_lora_main.dura_real_gain_fit import as_complex


RUN = '20261130-phase1-wisig-rx14-decomposition-s2026115265-r01'
PARENTS = (*(name for name,_ in screen.WISIG_PANELS), split_action.WISIG_RESERVE)
RX, RX_INDEX, COUNT, SEED = '14-7', 2, 2400, 2026115265
GPU = 3
NAMES = ('anchor', 'single')


def panel(project):
    from experiments.pamf_lora_main.dura_real_gain_formal_score import validate_frozen

    runs = Path(project)/'runs'
    candidate = runs/formal.RUN
    validate_frozen(candidate, formal.COUNT, 'fusion')
    ids = np.load(runs/screen.REFERENCE/'physical_ids.npy', allow_pickle=False)
    if not np.array_equal(ids,np.load(candidate/'physical_ids.npy',allow_pickle=False)):
        raise ValueError('Expected exact matching formal physical IDs')
    union = set()
    for key in PARENTS:
        old = read(runs/key/'panel.json')
        if old['receiver'] != RX or old['status'] != 'FIXED_BEFORE_PREDICTION':
            raise ValueError('Expected receiver-only historical panel')
        union.update(old['physical_ids'])
    allowed = np.asarray(average.receiver_indices(ids, RX_INDEX))
    matches = allowed[np.isin(ids[allowed],tuple(union))]
    if len(matches) != COUNT or len(union) != COUNT:
        raise ValueError('Expected the fixed exposed RX14-7 union')
    return dict(status='FIXED_BEFORE_PREDICTION', receiver=RX, count=COUNT, seed=SEED,
        physical_ids=ids[matches].tolist(), reference_indices=matches.tolist(),
        historic_exposure=True, source_panels=list(PARENTS))


def validate(values):
    if set(values) != {name+'_'+view for view in screen.VIEWS for name in NAMES}:
        raise ValueError('Both diagnostic methods and views must freeze')
    if any(v.shape != (COUNT,) or v.dtype != np.int16 or ((v<0)|(v>=6)).any() for v in values.values()):
        raise ValueError('Malformed fixed-head diagnostic decisions')


@torch.no_grad()
def predict(rt):
    numerical_policy()
    project, root = Path(rt['project']), Path(rt['run_root'])
    chosen = panel(project)
    write(root/'panel.json',chosen)
    cp = paired.fitted_checkpoint(dict(rt,run_id=formal.SOURCE,run_root=str(project/'runs'/formal.SOURCE)))
    _, source, allowed, anchor, model, reader = paired.models(rt,load_reader=True)
    gain, model = paired.load_fitted_branch(cp,model)

    def classify(raw):
        y = as_complex(raw)
        base = anchor(y)
        wave, _ = gain(base,y,model(y))
        return reader(base),reader(wave)

    if any(z.shape != (2,) for z in classify(source[allowed[:2]])):
        raise ValueError('Real-source checkpoint smoke did not produce both decisions')
    print('SOURCE_NO_QUERY_SMOKE_PASS wisig',flush=True)
    output = {}
    for view, signals in screen.wisig_observations(rt,chosen):
        batches = [classify(signals[i:i+64]) for i in range(0,COUNT,64)]
        for name, rows in zip(NAMES,zip(*batches,strict=True),strict=True):
            output[name+'_'+view] = np.concatenate(rows)
        print('RX14_DIAGNOSTIC_PREDICTED',view,COUNT,flush=True)
    validate(output)
    with (root/'screen.npz').open('xb') as store:
        np.savez(store,**output)
    write(root/'screen-frozen.json',marker())


def marker():
    return dict(status='PREDICTIONS_FROZEN', receiver=RX, count=COUNT, methods=list(NAMES),
        views=list(screen.VIEWS), formal_run=formal.RUN, weight_run=formal.SOURCE,
        target_truth_read=False, target_fitting=False)


def dispatch(runtime):
    rt = read(runtime)
    if rt['run_id'] != RUN or rt['dataset'] != 'wisig':
        raise ValueError('Unexpected decomposition run')
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        free = dict(line.replace(' ','').split(',') for line in subprocess.check_output(
            ['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True).splitlines())
        if int(free[str(GPU)]) < 8192:
            raise RuntimeError('Insufficient capacity for diagnostic prediction')
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(GPU),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        with (root/'predict.log').open('x',encoding='utf8') as log:
            child = subprocess.Popen([sys.executable,'-u','-m',__spec__.name,'predict',str(runtime)],
                env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            write(root/'state.json',dict(status='PREDICT',gpu=GPU,pid=child.pid))
            if child.wait():
                raise RuntimeError('Diagnostic worker failed. Preserve partial artifacts.')
        write(root/'state.json',dict(status='PREDICTIONS_FROZEN'),exclusive=False)
    except Exception as error:
        write(root/'state.json',dict(status='FAILED',error=str(error)),exclusive=False)
        raise


def summarize(dataset,predictions,labels,*,receiver,seed):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import paired as paired_counts

    predictions['four_phase'] = predictions.pop('candidate')
    pairs = (('anchor','dura'),('single','anchor'),('four_phase','single'),
             ('four_phase','anchor'),('four_phase','dura'),('single','dura'))
    return dict(status='RX_DIAGNOSTIC_SCORED', dataset=dataset, receiver=receiver, count=len(labels),
        truth_last=True, previously_scored_panel=True,
        accuracy_percent={k:{v:float(100*(z==labels).mean()) for v,z in p.items()} for k,p in predictions.items()},
        paired={f'{a}_vs_{b}':{v:paired_counts(predictions[a][v],predictions[b][v],labels,seed)
                               for v in screen.VIEWS} for a,b in pairs})


def score(args):
    from experiments.pamf_lora_main.dura_real_gain_formal_score import load_vector
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import score_wisig

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU scorer and unused output required')
    root = args.project/'runs'/RUN
    chosen = panel(args.project)
    if read(root/'panel.json') != chosen or read(root/'screen-frozen.json') != marker():
        raise ValueError('Expected the fixed diagnostic predictions before truth')
    with np.load(root/'screen.npz',allow_pickle=False) as stored:
        values = {k:stored[k].copy() for k in stored.files}
    validate(values)
    rows = chosen['reference_indices']
    candidate = args.project/'runs'/formal.RUN
    four = {view:load_vector(candidate/f'{view}.prediction.npy',formal.COUNT,6)[rows] for view in screen.VIEWS}
    additional = {name:{view:values[name+'_'+view] for view in screen.VIEWS} for name in NAMES}
    write(args.output,score_wisig(args,chosen,four,additional=additional,summarize=summarize))


def publish(repo,output,context,ssh_config):
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import source_paths
    from experiments.pamf_lora_main.publish import release,release_commit

    data = read(context)
    rt = {k:data[k] for k in ('project','python','frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs,releases = project/'runs',project/'releases'
    external = source_paths(project) + [runs/screen.REFERENCE,runs/formal.SOURCE,runs/formal.RUN,*(runs/p for p in PARENTS)]
    rt.update(dataset='wisig',run_id=RUN,runner=__spec__.name,code_commit=release_commit(repo),
        release_root=str(releases/f'{RUN}-release'),run_root=str(runs/RUN),external_releases=list(map(str,external)))
    release(repo,output,rt,ssh_config,archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    for a in ('predict','dispatch'):
        sub.add_parser(a).add_argument('runtime',type=Path)
    pub,truth = sub.add_parser('publish'),sub.add_parser('score')
    for command,keys in ((pub,('repo','output','context','ssh-config')),(truth,('project','output'))):
        for key in keys:
            command.add_argument('--'+key,type=Path,required=True)
    args = parser.parse_args()
    if args.action=='publish':
        fields = vars(args).copy()
        del fields['action']
        publish(**fields)
    elif args.action=='score':
        score(args)
    elif args.action=='dispatch':
        dispatch(args.runtime)
    else:
        predict(read(args.runtime))
