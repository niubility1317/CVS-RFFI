"""Source-fit a DURA-conditioned gain and a fresh WiSig two-stage anchor."""

import argparse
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


def proof_fields(dataset, *, dual=False):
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
    seed = (DUAL_SEEDS if dual else SEEDS)[dataset]
    torch.manual_seed(seed)
    gain = method.ConditionedRealGain().to(DEVICE)
    start = monotonic()
    if dual:
        trainer = partial(dual_view.fit_lora,seed=seed) if dataset=='lora' else dual_view.fit_wisig
    else:
        trainer = fit_lora if dataset=='lora' else fit_wisig
    student,count,domains,training_start,frozen_params = trainer(rt,gain,np.random.default_rng(seed),smoke=smoke)
    if smoke:
        print('SOURCE_NO_QUERY_SMOKE_PASS',dataset,flush=True)
        return
    torch.cuda.synchronize()
    proof = proof_fields(dataset,dual=dual)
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


def original_r17_views(predictions):
    original = {v:predictions['original_r17_'+v] for v in screen.VIEWS}
    if any(val.shape!=(COUNTS['wisig'],) or val.dtype!=np.int16 or ((val<0)|(val>=6)).any()
           for val in original.values()):
        raise ValueError('Incomplete original R17 blind diagnostics')
    return original


@torch.no_grad()
def predict(rt):
    numerical_policy()
    dataset,root = rt['dataset'],Path(rt['run_root'])
    dual = rt['run_id']==DUAL_RUNS[dataset]
    checkpoint = torch.load(root/'model.pt',map_location=DEVICE,weights_only=True)
    recorded = read(root/'fit.json')
    if checkpoint['proof']!=recorded or any(recorded.get(k)!=v for k,v in proof_fields(dataset,dual=dual).items()):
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
        build = partial(method.lora_features,legacy.model,physical)
        observations = screen.lora_observations(rt,panel,joint,batch_size=batch)
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

        source,allowed,original,physical,reader = wisig_paths(rt,load_reader=True,uncompressed_anchor=True)
        if dual:
            student = physical.r17.eval().requires_grad_(False)
            student.prior.load_state_dict(checkpoint['student'],strict=True)
            build = partial(dual_view.wisig_features,student)
        else:
            student = StageDistilled().to(DEVICE).eval().requires_grad_(False)
            student.load_state_dict(checkpoint['student'],strict=True)
            build = lambda wave: method.wisig_features(student,wave)[0]
        observations = ((v,(rows[i:i+batch] for i in range(0,len(rows),batch)))
                        for v,rows in screen.wisig_observations(rt,panel))

    def recover(signal):
        context = build(signal)
        return context[0],gain(*context),None

    def classify(raw):
        received = as_complex(raw)
        anchor,recovered,_ = recover(received)
        ratio = ((recovered-anchor).abs().norm(dim=-1)/anchor.abs().norm(dim=-1).clamp_min(1e-8)).tanh()
        result = (reader(recovered),reader(anchor),np.asarray(ratio.tolist(),dtype=np.float32))
        return result if dataset=='lora' else (*result,reader(original(received)))

    prior.latency(root,dataset,source[allowed[:1]],recover,reader)
    if classify(source[allowed[:2]])[0].shape!=(2,):
        raise ValueError('Expected the real frozen default head on a source-only batch')
    print('SOURCE_NO_QUERY_SMOKE_PASS',dataset,flush=True)
    output = {}
    extra = () if dataset=='lora' else ('original_r17_',)
    for view,batches in observations:
        screen.store_view(output,view,batches,classify,auxiliary=extra)
    if dataset=='wisig':
        original_r17_views(output)
    screen.write_predictions(root,dataset,(DUAL_RX if dual else RX)[dataset],COUNTS[dataset],output)


def score(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import finish, paired, score_lora, score_wisig

    if os.environ.get('CUDA_VISIBLE_DEVICES')!='' or args.output.exists():
        raise ValueError('Independent CPU truth-last scoring requires an unused output')
    dataset = args.dataset
    policy = dict(receivers=DUAL_RX if args.dual_views else RX,counts=COUNTS,
                  seeds=DUAL_SEEDS if args.dual_views else SEEDS)
    panel,predictions = screen.frozen(args.screen,dataset,**policy)
    _,other_predictions = screen.frozen(args.other_screen,'wisig' if dataset=='lora' else 'lora',**policy)
    original = original_r17_views(other_predictions if dataset=='lora' else predictions)
    candidate = {v:predictions[v] for v in screen.VIEWS}
    extra = {'frozen_anchor':{v:predictions['anchor_'+v] for v in screen.VIEWS}}
    if dataset=='wisig':
        extra['original_r17'] = original

    def summarize(label, all_predictions, truth, *, receiver, seed):
        result = finish(label,all_predictions,truth,receiver=receiver,seed=seed)
        if label=='wisig':
            anchor, original = all_predictions['frozen_anchor'],all_predictions['original_r17']
            result['new_anchor_vs_original_r17'] = {v:paired(anchor[v],original[v],truth,seed) for v in screen.VIEWS}
        return result

    compare = score_lora if dataset=='lora' else score_wisig
    result = compare(args,panel,candidate,additional=extra,summarize=summarize)
    result['dose'] = {v:dict(applied=int(np.count_nonzero(predictions['dose_'+v])),
                            mean=float(predictions['dose_'+v].mean()),
                            label_changes=int((candidate[v]!=extra['frozen_anchor'][v]).sum())) for v in screen.VIEWS}
    write(args.output,result)
    print('NATIVE_CONDITIONED_TRUTH_LAST_SCORED',dataset,args.output,flush=True)


def publish(repo, output, context, ssh_config, dataset, dual_views=False):
    from experiments.pamf_lora_main.publish import release, release_commit
    from experiments.pamf_lora_main.w24_wide_transfer import TRAIN_RUN

    data = read(context)
    rt = {k:data[k] for k in ('project','python','frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs,releases = project/'runs',project/'releases'
    full = releases/'20261122-phase1-lora-full-aligned-data-r01-release'
    if dataset=='lora':
        previous = DUAL_LORA_PREVIOUS if dual_views else LORA_PREVIOUS
        external = [full,runs/LORA_ACTION,runs/LORA_GAIN,releases/f'{LORA_GAIN}-release',
                    releases/f'{TRAIN_RUN}-release',runs/previous/'panel.json']
        extras = ()
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import source_paths

        previous = DUAL_WISIG_PREVIOUS if dual_views else WISIG_PREVIOUS
        external = source_paths(project)[1:] + [runs/screen.REFERENCE,*(runs/p/'panel.json' for p in previous)]
        extras = ('tools/r17_activation_factorization.py',)
    name = (DUAL_RUNS if dual_views else RUNS)[dataset]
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
        command.add_argument('--dual-views',action='store_true')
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
        if rt['run_id'] not in (RUNS[dataset],DUAL_RUNS[dataset]):
            raise ValueError('Unexpected native conditioned-gain run')
        if args.action=='dispatch':
            panel = DUAL_PANEL if rt['run_id']==DUAL_RUNS[dataset] else PANEL
            stages.run_stages(args.runtime,rt,__spec__.name,panel)
        elif args.action=='predict':
            predict(rt)
        else:
            fit(rt,smoke=args.action=='smoke')
