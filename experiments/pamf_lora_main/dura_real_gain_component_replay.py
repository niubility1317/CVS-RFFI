"""Replay frozen restoration components for receiver-specific Practical diagnostics."""

import argparse
from functools import partial
from itertools import product
import os
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair


RUNS = {'lora': '20261202-diagnostic-lora-rtl4-clean-source-support-s2026121201-r01',
        'wisig': '20261202-diagnostic-wisig-r69-r17-component-replay-s2026121209-r01'}
PARENTS = {'lora': '20261202-phase1-lora-r17-source-support-s2026121181-r01',
           'wisig': '20261202-phase1-wisig-r17-source-support-s2026121189-r01'}
RX = {'lora': 'rtl_4', 'wisig': 'index-2'}
WISIG_HARDWARE = '14-7'
SEEDS = {'lora': 2026121201, 'wisig': 2026121051}
COUNTS = {'lora': 600, 'wisig': 600}
POLICY = dict(receivers=RX, counts=COUNTS, seeds=SEEDS)
VIEWS = {'lora': ('clean',), 'wisig': ('clean', 'practical_low_suburban')}
GPUS = {'lora': (3, 0, 5, 7, 6), 'wisig': 1}
MINIMUM_FREE = {'lora': 8192, 'wisig': 6144}
PARTS = ('r02', 'r07', 'priors')
CHOICES = ('r17', 'r69')
MATRIX = tuple(product(CHOICES, repeat=len(PARTS)))
CONTROLS = ('r17_full', 'r17_only_r69_variance', 'r69_only_r17_variance')
ARMS = tuple('_'.join(arm) for arm in MATRIX) + CONTROLS
CONTROL_ROOT = '20261128-phase1-wisig-dura-formal-control-s2026114425-r01'


def select_panel(rt):
    dataset = rt['dataset']
    if dataset == 'lora':
        ids = np.random.default_rng(SEEDS[dataset]).choice(2000, COUNTS[dataset], replace=False)
        return dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RX[dataset],
                    count=COUNTS[dataset], seed=SEEDS[dataset], historic_exposure=True,
                    blind_order_indices=ids.tolist(), diagnostic_only=True)
    root = Path(rt['project'])/'runs'/PARENTS[dataset]
    panel = read(root/'panel.json')
    scope = dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RX[dataset],
                 count=COUNTS[dataset], seed=SEEDS[dataset], historic_exposure=True)
    if (any(panel.get(k) != v for k,v in scope.items())
            or read(root/'state.json')['status'] != 'PREDICTIONS_FROZEN'):
        raise ValueError('Expected the previously frozen 14-7 diagnostic panel')
    return panel


def reconstruct(received, coarse, action, variance, priors):
    observed, current = complex_iq(received), complex_iq(coarse)
    noise = (variance.log().clamp(-16., 4.)/8.)[:,None,None].expand(-1,1,current.shape[-1])
    for prior in priors:
        innovation = action.adjoint(observed-action(current))
        cue = pair(innovation)
        cue = cue/(cue.square().mean((1,2),keepdim=True)+1e-6).sqrt()
        inputs = torch.cat((received,coarse,pair(current),cue,noise),dim=1)
        center = complex_iq(coarse+SCALE*prior(inputs))
        current = reused_map(action,center,current,variance[:,None],innovation)
    return current


def component_outputs(observed, models, estimator69):
    received = pair(observed)
    coarse = {name:model.frozen.coarse(received) for name,model in models.items()}
    states = {name:dict(r17=models['r17'].frozen.estimator(received,base),
                        r69=estimator69(models['r69'].frozen.estimator,received,base))
              for name,base in coarse.items()}
    priors = {'r17': tuple(models['r17'].prior)[1:], 'r69': tuple(models['r69'].prior)}
    if any(len(x)!=2 for x in priors.values()) or len(models['r17'].prior)!=3:
        raise ValueError('Expected two comparable stages and an original three-stage R17 control')

    def run(coarse_id, action_id, prior_id, *, variance_id=None, full=False):
        action, sigma = states[coarse_id][action_id]
        if variance_id is not None:
            sigma = states[coarse_id][variance_id][1]
        path = models['r17'].prior if full else priors[prior_id]
        return reconstruct(received,coarse[coarse_id],action,sigma,path)

    outputs = {'_'.join(k):run(*k) for k in MATRIX}
    outputs['r17_full'] = run('r17','r17','r17',full=True)
    outputs['r17_only_r69_variance'] = run('r17','r17','r17',variance_id='r69')
    outputs['r69_only_r17_variance'] = run('r69','r69','r69',variance_id='r17')
    return outputs, states


def predict_lora(rt):
    from experiments.pamf_lora_main import dura_real_gain_source_support_run as previous
    from experiments.pamf_lora_main.dura_real_gain_source_support import SourceSupportRecovery

    root = Path(rt['run_root'])
    parent = Path(rt['project'])/'runs'/PARENTS['lora']
    if (read(parent/'state.json')['status'] != 'PREDICTIONS_FROZEN'
            or PARENTS['lora'] != previous.RUNS['lora']):
        raise ValueError('Expected the fixed preceding candidate with both target predictions frozen')
    for name in ('fit.json','model.pt'):
        (root/name).symlink_to((parent/name).resolve(strict=True))
    adapt = partial(SourceSupportRecovery, anchor=previous.expected('lora')['source_anchor'])
    previous.base.predict(rt, fit_contract=previous.expected, receivers=RX, counts=COUNTS, views=VIEWS['lora'],
                          adapt=adapt, routing=previous.shared.ROUTING, screen_anchor='posterior')


def wisig_marker():
    return dict(status='PREDICTIONS_FROZEN',dataset='wisig',receiver=RX['wisig'],count=COUNTS['wisig'],
                views=list(VIEWS['wisig']),arms=list(ARMS),diagnostic_only=True,
                target_fitting=False,target_truth_read=False)


def check_wisig_predictions(values):
    if (set(values)!={f'{arm}__{view}' for arm in ARMS for view in VIEWS['wisig']}
            or any(x.shape!=(COUNTS['wisig'],) or x.dtype!=np.int16 or ((x<0)|(x>=6)).any()
                   for x in values.values())):
        raise ValueError('Incomplete or malformed frozen WiSig component predictions')


@torch.no_grad()
def predict_wisig(rt):
    from experiments.cric_dura_comparison.bootstrap import numerical_policy
    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
    from experiments.pamf_lora_main.dura_real_gain_fit import as_complex
    from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura

    numerical_policy()
    project,root = Path(rt['project']),Path(rt['run_root'])
    pipeline = load_dura(project)
    from experiments.pamf_stage2_inference.program import original
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths
    from experiments.pamf_lora_main.dura_real_gain_formal_score import validate_frozen

    source,allowed,anchor,physical,reader = wisig_paths(rt,load_reader=True,uncompressed_anchor=True)
    models = {'r69':pipeline.pipeline.model, 'r17':physical.r17.eval().requires_grad_(False)}
    runs = project/'runs'
    panel = read(root/'panel.json')
    parent = runs/PARENTS['wisig']
    with np.load(parent/'screen.npz',allow_pickle=False) as predictions:
        incumbent = {v:predictions['anchor_'+v].copy() for v in VIEWS['wisig']}
    official = runs/CONTROL_ROOT
    validate_frozen(official,168000)
    ids = np.load(official/'physical_ids.npy',allow_pickle=False)
    reference = np.load(runs/screen.REFERENCE/'physical_ids.npy',allow_pickle=False)
    selected = np.asarray(panel['reference_indices'])
    if not np.array_equal(ids,reference) or ids[selected].tolist()!=panel['physical_ids']:
        raise ValueError('Original formal DURA and the component panel must share physical IDs')

    def decisions(raw):
        state, estimates = component_outputs(raw,models,original.estimate)
        if not all(bool(state[k].isfinite().all()) for k in ARMS):
            raise FloatingPointError('A component readout became nonfinite')
        y = np.stack([reader(state[k]) for k in ARMS])
        scales = torch.stack([estimates[c][a][1]/SCALE**2 for c,a in product(CHOICES,repeat=2)],dim=1)
        if not bool(torch.isfinite(scales).all() and (scales>0).all()):
            raise FloatingPointError('Expected positive finite scalar variances')
        return state,y,np.asarray(scales.tolist(),dtype=np.float64)

    rehearsal = as_complex(source[allowed[:2]])
    source_outputs,source_pred,_ = decisions(rehearsal)
    expected, = pipeline(pair(rehearsal))
    torch.testing.assert_close(source_outputs['r69_r69_r69'],complex_iq(expected),rtol=3e-4,atol=5e-6)
    torch.testing.assert_close(source_outputs['r17_full'],anchor(rehearsal),rtol=3e-4,atol=5e-6)
    if source_pred.shape != (len(ARMS),2):
        raise ValueError('Expected the original default head in the real source smoke')
    print('COMPONENT_REAL_NO_QUERY_SMOKE_PASS',flush=True)
    outputs,variance = {},{}
    started = monotonic()
    for view,values in screen.wisig_observations(rt,panel,views=VIEWS['wisig']):
        predictions,ratios = [],[]
        for i in range(0,len(values),128):
            _,y,sigma = decisions(as_complex(values[i:i+128]))
            predictions.append(y)
            ratios.append(sigma)
        combined = np.concatenate(predictions,axis=1)
        formal = np.load(official/(view+'.prediction.npy'),mmap_mode='r',allow_pickle=False)
        if formal.shape!=(2,168000) or formal.dtype!=np.int16:
            raise ValueError('Unexpected frozen DURA comparison shape')
        required = {'r69_r69_r69':formal[1,selected], 'r17_full':incumbent[view]}
        mismatch = {k:int((combined[ARMS.index(k)]!=v).sum()) for k,v in required.items()}
        if any(mismatch.values()):
            raise ValueError(f'Pure frozen endpoints must replay on the diagnostic panel: {view} {mismatch}')
        outputs.update({f'{arm}__{view}':p for arm,p in zip(ARMS,combined,strict=True)})
        ratios = np.concatenate(ratios)
        variance[view] = {'_'.join(k):dict(median=float(np.median(ratios[:,i])),p90=float(np.quantile(ratios[:,i],.90)))
                          for i,k in enumerate(product(CHOICES,repeat=2))}
        print('WISIG_COMPONENT_VIEW',view,len(values),mismatch,flush=True)
    check_wisig_predictions(outputs)
    with (root/'screen.npz').open('xb') as stream:
        np.savez(stream,**outputs)
    write(root/'technical.json',dict(elapsed_seconds=monotonic()-started,
          peak_cuda_bytes=torch.cuda.max_memory_allocated(),variance_ratio=variance,training_updates=0))
    write(root/'screen-frozen.json',wisig_marker())


def summarize_wisig(predictions, truth, receiver, seed):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import paired

    pairs = [('r69_r69_r69','r17_full'), ('r17_r17_r17','r17_full'),
             ('r17_only_r69_variance','r17_r17_r17'), ('r69_only_r17_variance','r69_r69_r69')]
    axes = {part:[] for part in PARTS}
    for axis,part in enumerate(PARTS):
        for arm in MATRIX:
            if arm[axis]=='r17':
                output = tuple('r69' if i==axis else v for i,v in enumerate(arm))
                names = '_'.join(output),'_'.join(arm)
                axes[part].append(names)
                pairs.append(names)
    views = VIEWS['wisig']
    comparisons = {a+'__vs__'+b:{v:paired(predictions[a][v],predictions[b][v],truth,seed)
                                 for v in views} for a,b in pairs}
    effects = {}
    samples = np.random.default_rng(seed+8).integers(0,len(truth),size=(2000,len(truth)))
    for part,edges in axes.items():
        effects[part] = {}
        for view in views:
            delta = np.mean([(predictions[a][view]==truth).astype(np.int8) -
                             (predictions[b][view]==truth).astype(np.int8) for a,b in edges],axis=0)
            effects[part][view] = dict(pp=float(delta.mean()*100.),
                     ci95_pp=(100.*np.quantile(delta[samples].mean(1),(.025,.975))).tolist())
    rates = {k:{v:float(100.*(p[v]==truth).mean()) for v in views} for k,p in predictions.items()}
    return dict(status='COMPONENT_DIAGNOSTIC_SCORED',receiver=receiver,count=len(truth),truth_last=True,
                diagnostic_only=True,accuracy_percent=rates,paired=comparisons,factorial_effects=effects)


def score(args):
    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as truth
    from experiments.pamf_lora_main.dura_real_gain_lifted_clean_replica import summarize

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU scoring requires an unused destination')
    lo,wi = (args.screen,args.other_screen) if args.dataset=='lora' else (args.other_screen,args.screen)
    if any(read(x/'state.json')['status']!='PREDICTIONS_FROZEN' for x in (lo,wi)):
        raise ValueError('Both preregistered diagnostic matrices must freeze before truth')
    lp,lora = screen.frozen(lo,'lora',**POLICY,views=VIEWS['lora'])
    wp = read(wi/'panel.json')
    required = dict(status='FIXED_BEFORE_PREDICTION',dataset='wisig',receiver=RX['wisig'],
                    count=COUNTS['wisig'],seed=SEEDS['wisig'],historic_exposure=True)
    if any(wp.get(k)!=v for k,v in required.items()) or read(wi/'screen-frozen.json')!=wisig_marker():
        raise ValueError('Expected all fixed blind component readouts before truth')
    with np.load(wi/'screen.npz',allow_pickle=False) as archive:
        wi_output = {k:archive[k].copy() for k in archive.files}
    check_wisig_predictions(wi_output)
    if args.dataset == 'lora':
        result = truth.score_lora(args,lp,{'clean':lora['clean']},
                                  additional={'same_forward_anchor':{'clean':lora['anchor_clean']}},
                                  summarize=summarize,views=VIEWS['lora'])
        result['truth_last'] = True
    else:
        arms = {a:{v:wi_output[a+'__'+v] for v in VIEWS['wisig']} for a in ARMS}

        def analyze(dataset,predictions,labels,*,receiver,seed):
            predictions['r69_r69_r69'] = predictions.pop('candidate')
            source = args.project/'runs'/'20260927-phase1-baselines-final-clean-satellite-m5-r01/data/truth.json'
            index = read(source)
            hardware = {str(index[packet]['receiver']) for packet in wp['physical_ids']}
            if hardware != {WISIG_HARDWARE}:
                raise ValueError('Expected the registered 14-7 truth-side receiver')
            result = summarize_wisig(predictions,labels,receiver,seed)
            result['receiver_hardware'] = WISIG_HARDWARE
            return result

        result = truth.score_wisig(args,wp,arms.pop('r69_r69_r69'),additional=arms,
                                   summarize=analyze,views=VIEWS['wisig'])
    write(args.output,result)
    print('RECEIVER_COMPONENT_INDEPENDENT_SCORE',args.dataset,args.output,flush=True)


def publish(args):
    if args.dataset=='lora':
        from experiments.pamf_lora_main.dura_real_gain_source_support_run import base

        parent = PARENTS['lora']
        base.publish(args.repo,args.output,args.context,args.ssh_config,'lora',runner=__spec__.name,
                     runs_by_dataset=RUNS,panel_history=(),
                     additional_sources=tuple(f'{parent}/{n}' for n in ('fit.json','model.pt','state.json')))
        return
    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import source_paths
    from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import R69_RELEASE, R69_RUN
    from experiments.pamf_lora_main.publish import release, release_commit

    context = read(args.context)
    runtime = {key:context[key] for key in ('project','python','frozen_sources')}
    root = PurePosixPath(runtime['project'])
    runs,releases = root/'runs',root/'releases'
    name = RUNS['wisig']
    prerequisites = (*source_paths(root)[1:],runs/screen.REFERENCE,runs/R69_RUN,releases/R69_RELEASE,
                     runs/PARENTS['wisig'],runs/CONTROL_ROOT)
    runtime.update(run_id=name, dataset='wisig', runner=__spec__.name, code_commit=release_commit(args.repo),
                   release_root=str(releases/f'{name}-release'),run_root=str(runs/name),
                   external_releases=list(map(str,prerequisites)))
    release(args.repo,args.output,runtime,args.ssh_config,archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    for action in ('dispatch','predict'):
        sub.add_parser(action).add_argument('runtime',type=Path)
    pub,truth = sub.add_parser('publish'),sub.add_parser('score')
    for key in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+key,type=Path,required=True)
    for key in ('screen','other-screen','output','control-root','historical-root','dataset-root','project'):
        truth.add_argument('--'+key,type=Path,required=key in ('screen','other-screen','output'))
    for action in (pub,truth):
        action.add_argument('--dataset',choices=tuple(RUNS),required=True)
    args = parser.parse_args()
    if args.action=='publish':
        publish(args)
        return
    if args.action=='score':
        score(args)
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected fixed component diagnostic run')
    if args.action=='dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime,rt,__spec__.name,select_panel,gpu_index=GPUS[dataset],
                   minimum_free_mib=MINIMUM_FREE[dataset],stages=('predict',))
    else:
        (predict_lora if dataset=='lora' else predict_wisig)(rt)


if __name__=='__main__':
    main()
