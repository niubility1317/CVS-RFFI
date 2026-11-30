"""Source-fit a DURA-conditioned gain and a fresh WiSig two-stage anchor."""

import argparse
from copy import deepcopy
from functools import partial
import os
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_cue_fit as cue
from experiments.pamf_lora_main import dura_real_gain_dual_views as dual_view
from experiments.pamf_lora_main import dura_real_gain_first_increment as increment
from experiments.pamf_lora_main import dura_real_gain_first_stage as early
from experiments.pamf_lora_main import dura_real_gain_native_conditioning as method
from experiments.pamf_lora_main import dura_real_gain_paired_run as stages
from experiments.pamf_lora_main import dura_real_gain_spectral_prior_run as prior
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, as_complex
from experiments.pamf_lora_main.dura_real_gain_spectral_prior import packet_error
from experiments.pamf_r65_four_route.stage_polyphase import StageDistilled
from experiments.pamf_restoration.models import complex_iq, pair


RUNS = {'lora':'20261130-phase1-lora-native-conditioned-gain-s2026115441-r01',
        'wisig':'20261130-phase1-wisig-native-conditioned-gain-s2026115453-r01'}
SEEDS = {'lora':2026115441,'wisig':2026115453}
RX = {'lora':'rtl_3','wisig':'14-7'}
COUNTS = dict.fromkeys(RUNS,1200)
STEPS = {'lora':1200,'wisig':2400}
WISIG_DOMAIN, WISIG_MICRO = 800,4
LORA_PREVIOUS = '20261128-phase1-lora-group-clip-replicate-s2026114321-r01'
WISIG_PREVIOUS = (*prior.WISIG_PREVIOUS,prior.RUNS['wisig'])
PANEL = partial(prior.select_panel,receivers=RX,seeds=SEEDS,counts=COUNTS,lora_previous=LORA_PREVIOUS,
                wisig_previous=WISIG_PREVIOUS,wisig_exposed=8400)
WISIG_NAMESPACE = 'wisig-native-conditioned-gain-2450-source-v1'
DUAL_RUNS = {'lora':'20261130-phase1-lora-dual-view-real-gain-s2026115467-r01',
             'wisig':'20261130-phase1-wisig-dual-view-real-gain-s2026115479-r01'}
DUAL_SEEDS = {'lora':2026115467,'wisig':2026115479}
DUAL_RX = {'lora':'rtl_4','wisig':'14-7'}
DUAL_LORA_PREVIOUS = '20261128-phase1-lora-balanced-restore-replicate-s2026114377-r01'
DUAL_WISIG_PREVIOUS = (*WISIG_PREVIOUS,RUNS['wisig'])
DUAL_PANEL = partial(prior.select_panel,receivers=DUAL_RX,seeds=DUAL_SEEDS,counts=COUNTS,
                     lora_previous=DUAL_LORA_PREVIOUS,lora_exposed=600,wisig_previous=DUAL_WISIG_PREVIOUS,
                     wisig_exposed=9600)
EARLY_RUNS = {'lora':'20261130-phase1-lora-first-stage-gain-s2026115517-r01',
              'wisig':'20261130-phase1-wisig-first-stage-gain-s2026115529-r01'}
EARLY_SEEDS = {'lora':2026115517,'wisig':2026115529}
EARLY_RX,EARLY_COUNTS = {'lora':'rtl_7','wisig':'14-7'},{'lora':800,'wisig':1200}
EARLY_LORA_PREVIOUS = '20261130-phase1-lora-phase-average-s2026115225-r01'
EARLY_WISIG_PREVIOUS = (*DUAL_WISIG_PREVIOUS,DUAL_RUNS['wisig'])
EARLY_PANEL = partial(prior.select_panel,receivers=EARLY_RX,seeds=EARLY_SEEDS,counts=EARLY_COUNTS,
                      lora_previous=EARLY_LORA_PREVIOUS,lora_exposed=1200,wisig_previous=EARLY_WISIG_PREVIOUS,
                      wisig_exposed=10800)
CARRY_RUNS = {'lora':'20261130-phase1-lora-first-increment-s2026115541-r01',
              'wisig':'20261130-phase1-wisig-first-increment-s2026115553-r01'}
CARRY_SEEDS = {'lora':2026115541,'wisig':2026115553}
CARRY_RX,CARRY_COUNTS = {'lora':'rtl_8','wisig':'14-7'},{'lora':800,'wisig':1200}
CARRY_LORA_PREVIOUS = '20261130-phase1-lora-paired-channel-s2026115281-r01'
CARRY_WISIG_PREVIOUS = (*EARLY_WISIG_PREVIOUS,EARLY_RUNS['wisig'])
CARRY_PANEL = partial(prior.select_panel,receivers=CARRY_RX,seeds=CARRY_SEEDS,counts=CARRY_COUNTS,
                      lora_previous=CARRY_LORA_PREVIOUS,lora_exposed=1200,wisig_previous=CARRY_WISIG_PREVIOUS,
                      wisig_exposed=12000)


def proof_fields(dataset, *, dual=False, first_map=False, first_increment=False):
    lora = dataset=='lora'
    result = dict(status='SOURCE_FROZEN',dataset=dataset,seed=SEEDS[dataset],steps=STEPS[dataset],
        source_U_count=6000 if lora else 12000,domains=5 if lora else 15,target_reads=0,
        training_TX_reads=0,source_V_reads=0,pseudo_labels=0,physical_exact_action_reads=0,
        training_F_reads=int(lora),training_F_forwards=2*STEPS[dataset] if lora else 0,
        practical_reads=0 if lora else None,source_observations_per_packet=1,source_visits_per_packet=1 if lora else 12,
        frozen_lora_anchor=int(lora),random_wisig_student=not lora,
        teacher_R17_source_packets=0 if lora else 12000,
        method='native_conditioned_real_gain',max_edit=method.MAX_EDIT)
    if dual:
        result.update(seed=DUAL_SEEDS[dataset],steps=dual_view.STEPS,source_U_count=6000 if lora else 9000,
                      source_observations_per_packet=2,source_visits_per_packet=1 if lora else 2,
                      random_wisig_student=False,trainable_original_r17_priors=not lora,
                      teacher_R17_source_packets=0 if lora else 9000,
                      teacher_R17_source_waveforms=0 if lora else 27000,
                      method='dual_view_conditioned_real_gain')
    if first_map:
        result.update(seed=EARLY_SEEDS[dataset],steps=early.STEPS[dataset],source_U_count=6000 if lora else 12000,
                      source_visits_per_packet=1 if lora else 2,
                      random_wisig_student=False,trainable_original_r17_priors=not lora,
                      teacher_R17_source_waveforms=0 if lora else 12000,early_map_supervision=not lora,
                      method='first_stage_conditioned_real_gain')
    if first_increment:
        result.update(seed=CARRY_SEEDS[dataset],steps=increment.STEPS,source_U_count=12000,
                      source_visits_per_packet=1 if lora else 3,training_F_forwards=2*increment.STEPS if lora else 0,
                      random_wisig_student=False,trainable_original_r17_priors=False,
                      trained_first_prior_copy=True,early_map_supervision=True,
                      teacher_R17_source_waveforms=0 if lora else 24000,
                      method='first_stage_increment_real_gain')
    return result


def fit_lora(rt, gain, rng, *, smoke):
    physical,legacy,_,batch,aperture,teacher,_,count,domains = cue.lora_fit_paths(
        rt,rng,smoke=smoke,unique_per_rx=STEPS['lora'],strong_seed=SEEDS['lora'])
    physical.eval().requires_grad_(False)
    params = list(gain.parameters())
    optimizer = torch.optim.AdamW(params,lr=2e-4,weight_decay=1e-4)
    started = monotonic()
    for step in range(1,2 if smoke else STEPS['lora']+1):
        clean,observed = batch(step)
        both = torch.cat((observed,clean))
        inputs = method.lora_features(legacy,physical,both)
        anchor,clean_anchor = inputs[0].chunk(2)
        fused,preserved = gain(*inputs).chunk(2)
        if step==1:
            with torch.no_grad():
                torch.testing.assert_close(inputs[0],legacy(both),rtol=0.,atol=0.)
                torch.testing.assert_close(fused,anchor,rtol=0.,atol=0.)
        clean_ap,fused_ap = aperture(torch.cat((clean,fused))).chunk(2)
        with torch.no_grad():
            teacher_clean = teacher(clean_ap)[1]
        feature = 1.-F.cosine_similarity(teacher(fused_ap)[1],teacher_clean,dim=-1,eps=1e-6).mean()
        visible = torch.complex(fused_ap[:,:,0],fused_ap[:,:,1]).flatten(1)
        reference = torch.complex(clean_ap[:,:,0],clean_ap[:,:,1]).flatten(1)
        loss = 2*feature+.25*packet_error(visible,reference).mean()+4*packet_error(preserved,clean_anchor).mean()
        dual_view.update(step,'lora',loss,optimizer,params,(gain,) if step==1 else ())
    if any(p.grad is not None for p in teacher.parameters()):
        raise ValueError('LoRa E104 must stay frozen')
    return None,count,domains,started,sum(p.numel() for p in physical.parameters())+sum(p.numel() for p in legacy.parameters())


@torch.no_grad()
def source_stage_targets(teacher, received):
    desired = [[],[]]
    for packets in received.split(128):
        outputs,_,_,_ = teacher.stage_outputs(pair(packets))
        for target,source in zip(desired,outputs[1:],strict=True):
            target.append(complex_iq(source))
    return tuple(torch.cat(stage) for stage in desired)


def fit_wisig(rt, gain, rng, *, smoke):
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths
    from experiments.pamf_r44_pruned_refine.models import spectral_error

    source,allowed,_,physical,reader = wisig_paths(rt,uncompressed_anchor=True)
    if reader is not None:
        raise ValueError('WiSig fit must not load the recognition reader')
    per_domain,micro,steps = (1,1,2) if smoke else (WISIG_DOMAIN,WISIG_MICRO,STEPS['wisig'])
    clean,observed,domains = cue.wisig_routed_source(rt,source,allowed,rng,count=per_domain,namespace=WISIG_NAMESPACE)
    teacher = physical.r17.eval().requires_grad_(False)
    target_first,target_last = source_stage_targets(teacher,observed)
    count = len(clean)
    visits = steps*micro//per_domain
    order = np.stack([np.concatenate([rng.permutation(per_domain) for _ in range(visits)]).reshape(steps,micro)
                      + group*per_domain for group in range(domains)],axis=1)
    torch.manual_seed(SEEDS['wisig'])
    student = StageDistilled().to(DEVICE)
    params = [*student.parameters(),*gain.parameters()]
    optimizer = torch.optim.AdamW(params,lr=2e-4,weight_decay=1e-4)
    started = monotonic()
    for step in range(1,steps+1):
        rows = torch.tensor(order[step-1].flatten().tolist(),device=DEVICE,dtype=torch.long)
        x,y = clean.index_select(0,rows),observed.index_select(0,rows)
        inputs,first = method.wisig_features(student,torch.cat((y,x)))
        anchor,_ = inputs[0].chunk(2)
        fused,preserved = gain(*inputs).chunk(2)
        if step==1:
            torch.testing.assert_close(fused,anchor,rtol=0.,atol=0.)
        fidelity = .5*(packet_error(first[:len(x)],target_first.index_select(0,rows)).mean()
                       +packet_error(anchor,target_last.index_select(0,rows)).mean())
        weight = 1.-.9*(step-1)/max(steps-1,1)
        loss = (packet_error(fused,x).mean()+.5*packet_error(anchor,x).mean()+weight*fidelity
                +.05*spectral_error(pair(fused),pair(x)).mean()+.5*packet_error(preserved,x).mean())
        # Random compact R02 starts as the identity. Its first update
        # introduces the measured residual needed to learn a directional gain.
        checked = {1:(student.frozen.coarse,student.frozen.estimator,student.prior),2:(gain,)}.get(step,())
        dual_view.update(step,'wisig',loss,optimizer,params,checked)
    return student,count,domains,started,0


def fit(rt, *, smoke):
    numerical_policy()
    dataset = rt['dataset']
    dual = rt['run_id']==DUAL_RUNS[dataset]
    first_map=rt['run_id']==EARLY_RUNS[dataset]
    carry=rt['run_id']==CARRY_RUNS[dataset]
    seed = (CARRY_SEEDS if carry else EARLY_SEEDS if first_map else DUAL_SEEDS if dual else SEEDS)[dataset]
    torch.manual_seed(seed)
    gain = method.ConditionedRealGain().to(DEVICE)
    start = monotonic()
    if carry:
        trainer = partial(increment.fit_lora,seed=seed) if dataset=='lora' else increment.fit_wisig
    elif first_map:
        trainer = partial(early.fit_lora,seed=seed) if dataset=='lora' else early.fit_wisig
    elif dual:
        trainer = partial(dual_view.fit_lora,seed=seed) if dataset=='lora' else dual_view.fit_wisig
    else:
        trainer = fit_lora if dataset=='lora' else fit_wisig
    student,count,domains,training_start,frozen_params = trainer(rt,gain,np.random.default_rng(seed),smoke=smoke)
    if smoke:
        print('SOURCE_NO_QUERY_SMOKE_PASS',dataset,flush=True)
        return
    torch.cuda.synchronize()
    proof = proof_fields(dataset,dual=dual,first_map=first_map,first_increment=carry)
    if (count,domains)!=(proof['source_U_count'],proof['domains']):
        raise ValueError('Actual source count differs from fixed schedule')
    gain_params = sum(p.numel() for p in gain.parameters())
    student_params = 0 if student is None else sum(p.numel() for p in student.parameters())
    proof.update(gain_param_count=gain_params,physical_param_count=student_params+frozen_params,
                 training_param_count=student_params+gain_params,seconds=monotonic()-start,
                 preparation_seconds=training_start-start,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    root = Path(rt['run_root'])
    with (root/'model.pt').open('xb') as file:
        torch.save(dict(proof=proof,gain=gain.state_dict(),student=None if student is None else student.state_dict()),file)
    write(root/'fit.json',proof)


def original_r17_views(predictions, prefix='original_r17_'):
    original = {v:predictions[prefix+v] for v in screen.VIEWS}
    if any(val.shape!=(COUNTS['wisig'],) or val.dtype!=np.int16 or ((val<0)|(val>=6)).any()
           for val in original.values()):
        raise ValueError('Incomplete original R17 blind diagnostics')
    return original


def first_map_views(predictions):
    return {arm:original_r17_views(predictions,arm+'_') for arm in ('trained_map1','original_map1')}


@torch.no_grad()
def predict(rt):
    numerical_policy()
    dataset,root = rt['dataset'],Path(rt['run_root'])
    dual = rt['run_id']==DUAL_RUNS[dataset]
    first_map=rt['run_id']==EARLY_RUNS[dataset]
    carry=rt['run_id']==CARRY_RUNS[dataset]
    measured_early = (first_map or carry) and dataset=='wisig'
    checkpoint = torch.load(root/'model.pt',map_location=DEVICE,weights_only=True)
    recorded = read(root/'fit.json')
    expected=proof_fields(dataset,dual=dual,first_map=first_map,first_increment=carry)
    if checkpoint['proof']!=recorded or any(recorded.get(k)!=v for k,v in expected.items()):
        raise ValueError('Expected the registered frozen native conditioned gain')
    gain = method.ConditionedRealGain().to(DEVICE).eval().requires_grad_(False)
    gain.load_state_dict(checkpoint['gain'],strict=True)
    panel = read(root/'panel.json')
    batch = cue.PREDICT_BATCH[dataset]
    if dataset=='lora':
        from experiments.pamf_lora_main.dura_real_gain_paired_lora import lora_classifier
        from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot

        joint,_,old,contract,frozen_reader,tracker,legacy,physical = boot(rt)
        source = joint.source_role(Path(old['source_root']),contract,'U_s')[0]
        allowed = np.arange(len(source))
        reader = lora_classifier(joint,frozen_reader,tracker)
        if carry:
            learned=deepcopy(physical.priors[0]).eval().requires_grad_(False)
            learned.load_state_dict(checkpoint['student'],strict=True)
            build=partial(increment.lora_features,legacy.model,physical,learned)
        else:
            build = partial(early.lora_features if first_map else method.lora_features,legacy.model,physical)
        observations = screen.lora_observations(rt,panel,joint,batch_size=batch)
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

        source,allowed,original,physical,reader = wisig_paths(rt,load_reader=True,uncompressed_anchor=True)
        if carry:
            student=physical.r17.eval().requires_grad_(False)
            learned=deepcopy(student.prior[0]).eval().requires_grad_(False)
            learned.load_state_dict(checkpoint['student'],strict=True)

            def build(wave):
                state=increment.wisig_context(student,wave)
                anchor=increment.wisig_original_from_context(student,wave,state)
                return increment.wisig_features(state,learned,anchor=anchor)
        elif dual or first_map:
            student = physical.r17.eval().requires_grad_(False)
            if first_map:
                original_stages=deepcopy(student)
            student.prior.load_state_dict(checkpoint['student'],strict=True)
            build = partial(early.wisig_features if first_map else dual_view.wisig_features,student)
        else:
            student = StageDistilled().to(DEVICE).eval().requires_grad_(False)
            student.load_state_dict(checkpoint['student'],strict=True)
            build = lambda wave: method.wisig_features(student,wave)[0]
        observations = ((v,(rows[i:i+batch] for i in range(0,len(rows),batch)))
                        for v,rows in screen.wisig_observations(rt,panel))

    def recover(signal):
        context = build(signal)
        first=None
        if measured_early or carry:
            context,first=context
        return context[0],gain(*context),first

    def classify(raw):
        received = as_complex(raw)
        anchor,recovered,mapped1 = recover(received)
        ratio = ((recovered-anchor).abs().norm(dim=-1)/anchor.abs().norm(dim=-1).clamp_min(1e-8)).tanh()
        if carry and dataset=='lora':
            candidate,base=increment.lora_prediction_arms(reader,recovered,anchor)
            return candidate,base,np.asarray(ratio.tolist(),dtype=np.float32)
        result = (reader(recovered),reader(anchor),np.asarray(ratio.tolist(),dtype=np.float32))
        if carry and dataset=='wisig':
            new_first,original_first=mapped1
            return (*result,result[1],reader(new_first),reader(original_first))
        if measured_early:
            original_first=early.wisig_features(original_stages,received,only_first=True)
            return (*result,reader(original(received)),reader(mapped1),reader(original_first))
        return result if dataset=='lora' else (*result,reader(original(received)))

    prior.latency(root,dataset,source[allowed[:1]],recover,reader)
    if classify(source[allowed[:2]])[0].shape!=(2,):
        raise ValueError('Expected the real frozen default head on a source-only batch')
    print('SOURCE_NO_QUERY_SMOKE_PASS',dataset,flush=True)
    output = {}
    extra = () if dataset=='lora' else ('original_r17_',)
    if measured_early:
        extra+=('trained_map1_','original_map1_')
    for view,batches in observations:
        screen.store_view(output,view,batches,classify,auxiliary=extra)
    if dataset=='wisig':
        original_r17_views(output)
    if measured_early:
        first_map_views(output)
    receivers=CARRY_RX if carry else EARLY_RX if first_map else DUAL_RX if dual else RX
    counts=CARRY_COUNTS if carry else EARLY_COUNTS if first_map else COUNTS
    screen.write_predictions(root,dataset,receivers[dataset],counts[dataset],output)


def score(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import finish, paired, score_lora, score_wisig

    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or args.output.exists():
        raise ValueError('Independent CPU truth-last scoring requires an unused output')
    dataset = args.dataset
    if args.first_increment:
        policy=dict(receivers=CARRY_RX,counts=CARRY_COUNTS,seeds=CARRY_SEEDS)
    elif args.first_map:
        policy=dict(receivers=EARLY_RX,counts=EARLY_COUNTS,seeds=EARLY_SEEDS)
    else:
        policy=dict(receivers=DUAL_RX if args.dual_views else RX,counts=COUNTS,seeds=DUAL_SEEDS if args.dual_views else SEEDS)
    panel,predictions = screen.frozen(args.screen,dataset,**policy)
    _,other_predictions = screen.frozen(args.other_screen,'wisig' if dataset=='lora' else 'lora',**policy)
    wisig_predictions=other_predictions if dataset=='lora' else predictions
    original = original_r17_views(wisig_predictions)
    measured_early=args.first_map or args.first_increment
    early_vectors = first_map_views(wisig_predictions) if measured_early else {}
    candidate = {v:predictions[v] for v in screen.VIEWS}
    extra = {'frozen_anchor':{v:predictions['anchor_'+v] for v in screen.VIEWS}}
    if dataset=='wisig':
        extra['original_r17'] = original
        extra.update(early_vectors)

    def summarize(label, all_predictions, truth, *, receiver, seed):
        result = finish(label,all_predictions,truth,receiver=receiver,seed=seed)
        if label=='wisig':
            anchor, original = all_predictions['frozen_anchor'],all_predictions['original_r17']
            result['new_anchor_vs_original_r17'] = {v:paired(anchor[v],original[v],truth,seed) for v in screen.VIEWS}
            if measured_early:
                trained, earlier=all_predictions['trained_map1'],all_predictions['original_map1']
                result['first_map_effect']={v:paired(trained[v],earlier[v],truth,seed) for v in screen.VIEWS}
        return result

    compare = score_lora if dataset=='lora' else score_wisig
    result = compare(args,panel,candidate,additional=extra,summarize=summarize)
    result['dose'] = {v:dict(applied=int(np.count_nonzero(predictions['dose_'+v])),
                            mean=float(predictions['dose_'+v].mean()),
                            label_changes=int((candidate[v]!=extra['frozen_anchor'][v]).sum())) for v in screen.VIEWS}
    write(args.output,result)
    print('NATIVE_CONDITIONED_TRUTH_LAST_SCORED',dataset,args.output,flush=True)


def publish(repo, output, context, ssh_config, dataset, dual_views=False, first_map=False, first_increment=False):
    from experiments.pamf_lora_main.publish import release, release_commit
    from experiments.pamf_lora_main.w24_wide_transfer import TRAIN_RUN

    data = read(context)
    rt = {k:data[k] for k in ('project','python','frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs,releases = project/'runs',project/'releases'
    full = releases/'20261122-phase1-lora-full-aligned-data-r01-release'
    if dataset=='lora':
        previous = (CARRY_LORA_PREVIOUS if first_increment else EARLY_LORA_PREVIOUS if first_map
                    else DUAL_LORA_PREVIOUS if dual_views else LORA_PREVIOUS)
        external = [full,runs/LORA_ACTION,runs/LORA_GAIN,releases/f'{LORA_GAIN}-release',
                    releases/f'{TRAIN_RUN}-release',runs/previous/'panel.json']
        extras = ()
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import source_paths

        previous = (CARRY_WISIG_PREVIOUS if first_increment else EARLY_WISIG_PREVIOUS if first_map
                    else DUAL_WISIG_PREVIOUS if dual_views else WISIG_PREVIOUS)
        external = source_paths(project)[1:] + [runs/screen.REFERENCE,*(runs/p/'panel.json' for p in previous)]
        extras = ('tools/r17_activation_factorization.py',)
    name = (CARRY_RUNS if first_increment else EARLY_RUNS if first_map else DUAL_RUNS if dual_views else RUNS)[dataset]
    rt.update(dataset=dataset,run_id=name,runner=__spec__.name,code_commit=release_commit(repo),
              native_target_root=str(full/'data/target'),release_root=str(releases/f'{name}-release'),
              run_root=str(runs/name),external_releases=list(map(str,external)))
    release(repo,output,rt,ssh_config,archive_extras=extras)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    for name in ('dispatch','smoke','fit','predict'):
        sub.add_parser(name).add_argument('runtime',type=Path)
    pub,truth = sub.add_parser('publish'),sub.add_parser('score')
    for key in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+key,type=Path,required=True)
    for key in ('screen','other-screen','output','control-root','historical-root','dataset-root','project'):
        truth.add_argument('--'+key,type=Path,required=key in ('screen','other-screen','output'))
    for command in (pub,truth):
        command.add_argument('--dataset',choices=tuple(RUNS),required=True)
        variant=command.add_mutually_exclusive_group()
        variant.add_argument('--dual-views',action='store_true')
        variant.add_argument('--first-map',action='store_true')
        variant.add_argument('--first-increment',action='store_true')
    args = parser.parse_args()
    if args.action=='publish':
        fields = vars(args).copy()
        del fields['action']
        publish(**fields)
    elif args.action=='score':
        score(args)
    else:
        rt = read(args.runtime)
        dataset = rt['dataset']
        if rt['run_id'] not in (RUNS[dataset],DUAL_RUNS[dataset],EARLY_RUNS[dataset],CARRY_RUNS[dataset]):
            raise ValueError('Unexpected native conditioned-gain run')
        if args.action=='dispatch':
            choices={RUNS[dataset]:PANEL,DUAL_RUNS[dataset]:DUAL_PANEL,EARLY_RUNS[dataset]:EARLY_PANEL,
                     CARRY_RUNS[dataset]:CARRY_PANEL}
            panel=choices[rt['run_id']]
            stages.run_stages(args.runtime,rt,__spec__.name,panel)
        elif args.action=='predict':
            predict(rt)
        else:
            fit(rt,smoke=args.action=='smoke')
