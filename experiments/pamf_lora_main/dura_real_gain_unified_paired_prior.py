"""Fit the native gain and MAP priors across independent source observations."""
import argparse
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_unified_branch_refit as base


RUNS = {'lora': '20261201-phase1-lora-unified-paired-prior-s2026120281-r01',
        'wisig': '20261201-phase1-wisig-unified-paired-prior-s2026120289-r01'}
SEEDS = {'lora': 2026120281, 'wisig': 2026120289}
RECEIVERS = {'lora': 'n210_1', 'wisig': '14-7'}
COUNTS = {'lora': 500, 'wisig': 1200}
STEPS = {'lora': 900, 'wisig': 1200}
BATCH = {'lora': 4, 'wisig': 20}
GPUS = {'lora': 5, 'wisig': 7}
LORA_PREVIOUS = (
    '20261128-phase1-lora-listwise-gate-replicate-s2026114065-r01',
    '20261128-phase1-lora-clean-listwise-guard-s2026114113-r01',
    '20261128-phase1-lora-class-balanced-guard-s2026114169-r01',
    '20261128-phase1-lora-spectral-route-guard-s2026114225-r01',
    '20261128-phase1-lora-group-clip-guard-s2026114329-r01',
)
POLICY = dict(receivers=RECEIVERS, counts=COUNTS, seeds=SEEDS)
NAMESPACE = 'unified-paired-priors-source-v1'


def history(dataset):
    return LORA_PREVIOUS if dataset == 'lora' else (*base.wisig_history(), base.RUNS['wisig'])


def select_panel(rt):
    dataset = rt['dataset']
    if dataset == 'wisig':
        from experiments.pamf_lora_main import dura_real_gain_spectral_prior_run as panels

        return panels.select_panel(rt, **POLICY, wisig_previous=history(dataset), wisig_exposed=19200)
    rx, seed = RECEIVERS[dataset], SEEDS[dataset]
    root = Path(rt['project'])/'runs'
    used = set()
    for name in LORA_PREVIOUS:
        panel = read(root/name/'panel.json')
        ids = set(panel['blind_order_indices'])
        if panel['receiver'] != rx or len(ids) != 300 or not ids <= set(range(2000)) or used & ids:
            raise ValueError('Expected five disjoint registered N210-1 development panels')
        used.update(ids)
    remaining = np.setdiff1d(np.arange(2000), list(used))
    return dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=rx, count=len(remaining),
                seed=seed, blind_order_indices=np.random.default_rng(seed).permutation(remaining).tolist(),
                historic_exposure=True, excluded_panels=list(LORA_PREVIOUS))


def render_lora_chunk(job):
    from experiments.pamf_lora_main.w24_native_full_channel import native_full_view

    scene, rows, waves = job
    return np.stack([native_full_view(wave, scene, 'synthetic-source-u', int(idx), NAMESPACE, fast=True)
                     for idx,wave in zip(rows,waves,strict=True)])


def independent_views(rt, original, source, indices, cached):
    from experiments.pamf_lora_main.dura_real_gain_multiview_source import SOURCE_SCENES, source_routed_view

    dataset = rt['dataset']
    directory = Path(rt['release_root']).resolve()
    sys.path.insert(0,str(directory))
    to_tensor = original.joint.as_complex
    routing = np.arange(len(indices)) % len(SOURCE_SCENES)
    if dataset == 'wisig':
        def render(visit):
            return to_tensor(source_routed_view(Path(rt['project']),source,indices,(routing+3*visit)%len(SOURCE_SCENES),
                             namespace=f'{NAMESPACE}/{visit}',archive_code=Path(rt['frozen_sources']['G'])/'code',
                             normalize_rms=True))
        return render(0),render(1)

    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import _select_channel_code

    packets = original.joint.source_io.packet_arrays(source,indices,dataset)
    routed = np.empty_like(packets)
    ranges = []
    for i,scene in enumerate(SOURCE_SCENES):
        group = np.flatnonzero((routing+3)%len(SOURCE_SCENES)==i)
        ranges.extend((scene,group[start:start+48]) for start in range(0,len(group),48))
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),
                             initializer=_select_channel_code,initargs=(directory/'code',)) as pool:
        inputs = ((scene,indices[block],packets[block]) for scene,block in ranges)
        for (_,block),rows in zip(ranges,pool.map(render_lora_chunk,inputs),strict=True):
            routed[block] = rows
    return cached,to_tensor(routed)


def endpoints(model, teacher, left, right, clean, *, branch_pair=None):
    received = torch.cat((left,right,clean))
    if branch_pair is None:
        branches = model.packet(received)[0], model.physical(received)[0]
    else:
        branches = branch_pair(model, received)
    waveforms = torch.stack(tuple(wave.unflatten(0,(3,len(clean))) for wave in branches),dim=1)
    return waveforms,teacher(waveforms.flatten(0,2)).unflatten(0,(3,len(branches),len(clean)))


@torch.no_grad()
def source_references(model, teacher, left, right, clean, clean_logits, batch, *, branch_pair=None):
    waveforms, scores = [], []
    for inputs in zip(left.split(batch),right.split(batch),clean.split(batch),strict=True):
        outputs, logits = endpoints(model,teacher,*inputs,branch_pair=branch_pair)
        waveforms.append(outputs[2])
        scores.append(logits)
    old_iq = torch.cat(waveforms,dim=1)
    old_logits = torch.cat(scores,dim=2)
    if not bool(old_iq.isfinite().all() & old_logits.isfinite().all()):
        raise FloatingPointError('Nonfinite original branch references')
    old_risk = base.risk(clean_logits[None,None],old_logits[:2])
    preferred = int(old_risk.mean((0,2)).argmin())
    return old_iq,old_logits,preferred


def loss_on_views(waveforms, logits, clean_logits, old_iq, old_logits):
    teacher = clean_logits[None,None]
    current_risk = base.risk(teacher,logits[:2])
    original_risk = base.risk(teacher,old_logits[:2])
    protect = torch.exp(-original_risk.amax(0).clamp_min(0.))
    posterior = logits[:2].detach().softmax(-1).mean(0).clamp_min(1e-9).log()
    agreement = base.risk(posterior,logits[:2]).mean()
    clean_iq = ((waveforms[2]-old_iq).abs().square().mean(-1)
                / old_iq.abs().square().mean(-1).clamp_min(1e-8)).mean()
    clean_risk = base.risk(old_logits[2],logits[2]).mean()
    held = (base.risk(old_logits[:2],logits[:2])*protect[None]).mean()
    difficult = .5*current_risk.mean()+.5*current_risk.amax(0).mean()
    return difficult + .35*agreement + 2.*held + 1.5*clean_risk + 12.*clean_iq


def choose(restored, local, posterior, weights, proof):
    branch = proof['protected_branch']
    if branch not in ('real_gain','posterior'):
        raise ValueError('Expected a source-selected native protected branch')
    trusted = local if branch == 'real_gain' else posterior
    return torch.where(weights[:,:1]>=.90,trusted,restored)


def expected(dataset):
    return dict(status='SOURCE_FROZEN',method='unified_independent_source_pair_priors',dataset=dataset,
                seed=SEEDS[dataset],steps=STEPS[dataset],source_U=base.SOURCE_COUNT,source_cache=base.CACHE,
                parent=base.PARENT,parent_formal=base.FORMAL_PARENT,source_views=2,
                trainable=['native_real_gain','R17_all_priors'],R02_R07_frozen=True,
                F_teacher='W24 E104' if dataset=='lora' else 'Tri-SIG-TIME SSL F0',
                teacher_soft_distributions=True,hard_pseudolabels=0,source_tx_reads=0,source_v_reads=0,
                target_reads=0,target_statistics_reads=0,routing='source_protected_branch')


def paired_training(model):
    return model, ((model.packet.gain,6e-5),(model.physical.priors,2.5e-5))


def load_source_cache(rt, original, ids, model, teacher, batch):
    dataset = rt['dataset']
    cache = original.parent.cache
    selected, used = cache.previous.fit_and_used(np.asarray(ids))
    if len(selected) != base.SOURCE_COUNT:
        raise ValueError('Unexpected paired source capacity')
    clean, cached, clean_logits, raw_logits = cache.load_fit(rt,dataset,selected,torch.device(base.DEVICE))
    probe = cache.source_contract(rt,dataset)['readout_batch']
    with torch.no_grad():
        tested = teacher(torch.cat((clean[:probe],cached[:probe])))
        torch.testing.assert_close(tested,torch.cat((clean_logits[:probe],raw_logits[:probe])),atol=1e-5,rtol=1e-5)
        base.native_parts(model,cached[:batch],dataset)
    return selected, used, clean, cached, clean_logits, probe


def prepare_pairs(rt, original, source, ids, model, teacher, *, batch, smoke, proof):
    selected, _, clean, cached, clean_logits, probe = load_source_cache(rt,original,ids,model,teacher,batch)
    if smoke:
        selected = selected[:batch]
        clean,cached,clean_logits = (x[:batch] for x in (clean,cached,clean_logits))
    left,right = independent_views(rt,original,source,selected,cached)
    return clean, left, right, clean_logits, probe, None


def fit(rt, *, smoke, fit_contract=expected, training_setup=paired_training, branch_pair=None,
        objective=loss_on_views, check_initial=None, prepare_source=prepare_pairs, batch_sizes=BATCH,
        teacher_factory=None, training_readout=None, reference_branches=None, training_endpoints=None):
    numerical_policy()
    dataset = rt['dataset']
    proof = fit_contract(dataset)
    seed = proof['seed']
    batch = batch_sizes[dataset]
    started = monotonic()
    torch.manual_seed(seed)
    original, source, ids, model, teacher = base.bind_source(rt,teacher_factory=teacher_factory)
    clean,left,right,clean_logits,probe,indices = prepare_source(
        rt,original,source,ids,model,teacher,batch=batch,smoke=smoke,proof=proof)
    if not smoke and len(clean) != proof['source_U']:
        raise ValueError('Expected fixed source fitting capacity')
    if left.shape != clean.shape or right.shape != clean.shape or torch.equal(left,right):
        raise ValueError('Expected independent native source observations')
    old_iq,old_logits,preferred = source_references(
        model,teacher,left,right,clean,clean_logits,probe,branch_pair=reference_branches)
    readout = teacher
    if training_readout is None:
        def compare(waves,scores,labels,reference_iq,reference_scores,_):
            return objective(waves,scores,labels,reference_iq,reference_scores)
    else:
        readout,compare = training_readout(teacher,clean,probe,proof,smoke=smoke)
    model, groups = training_setup(model)
    if smoke and check_initial is not None:
        check_initial(model, left)
    gradient_parts = []
    for part,_ in groups:
        part.requires_grad_(True)
        gradient_parts.extend(part if isinstance(part, torch.nn.ModuleList) else (part,))
    adam = torch.optim.AdamW([dict(params=part.parameters(),lr=rate) for part,rate in groups],weight_decay=1e-4)
    params = [item for group in adam.param_groups for item in group['params']]
    optimized = {id(p) for p in params}
    n = 1 if smoke else proof['steps']
    if indices is None:
        rng = np.random.default_rng(seed)
        rows = np.concatenate([rng.permutation(len(clean)) for _ in range((n*batch+len(clean)-1)//len(clean))])
        indices = rows[:n*batch].reshape(n,batch)
    if indices.shape != (n,batch):
        raise ValueError('Source update schedule differs from its fixed budget')
    indices = torch.tensor(indices.tolist(),dtype=torch.long,device=base.DEVICE)
    torch.cuda.synchronize()
    trained_at = monotonic()
    for step,row in enumerate(indices,1):
        adam.zero_grad(set_to_none=True)
        batch_views = (x.index_select(0,row) for x in (left,right,clean))
        if training_endpoints is None:
            restored,scores = endpoints(model,readout,*batch_views,branch_pair=branch_pair)
            auxiliary_loss = 0.
        else:
            restored,scores,auxiliary_loss = training_endpoints(model,readout,*batch_views)
        loss=compare(restored,scores,clean_logits.index_select(0,row),
                     old_iq.index_select(1,row),old_logits.index_select(2,row),row) + auxiliary_loss
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite paired source objective')
        loss.backward()
        if step==1 and any(not any(p.grad is not None and bool(p.grad.abs().any()) for p in part.parameters())
                           for part in gradient_parts):
            raise ValueError('Expected source gradients through every trained component')
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        adam.step()
        if step==1 or step%50==0:
            print('PAIR_SOURCE_STEP',dataset,step,float(loss.detach()),float(grad),flush=True)
            if training_endpoints is not None:
                print('PAIR_SOURCE_AUXILIARY',dataset,step,float(auxiliary_loss.detach()),flush=True)
    if any(p.grad is not None and id(p) not in optimized for p in model.parameters()):
        raise ValueError('Unexpected gradient through a frozen restoration component')
    torch.cuda.synchronize()
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS',dataset,flush=True)
        return
    branch_key = 'protected_branch' if proof['routing'] == 'source_protected_branch' else 'source_preferred_branch'
    reference_names = ('real_gain','posterior') if reference_branches is None else (proof['source_anchor'],)
    proof[branch_key] = reference_names[preferred]
    proof.update(parameters=sum(p.numel() for p in model.parameters()),
                trained_parameters=sum(p.numel() for p in params),preparation_seconds=trained_at-started,
                fit_seconds=monotonic()-trained_at,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    root=Path(rt['run_root'])
    with (root/'model.pt').open('xb') as stream:
        torch.save(dict(model=model.state_dict(),proof=proof),stream)
    write(root/'fit.json',proof)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    for name in ('dispatch','smoke','fit','predict'):
        sub.add_parser(name).add_argument('runtime',type=Path)
    pub,truth=sub.add_parser('publish'),sub.add_parser('score')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name,type=Path,required=True)
    for name in ('screen','other-screen','output','control-root','historical-root','dataset-root','project'):
        truth.add_argument('--'+name,type=Path,required=name in ('screen','other-screen','output'))
    for cmd in (pub,truth):
        cmd.add_argument('--dataset',choices=tuple(RUNS),required=True)
    args=parser.parse_args()
    if args.action=='publish':
        base.publish(args.repo,args.output,args.context,args.ssh_config,args.dataset,runner=__spec__.name,
                     runs_by_dataset=RUNS,panel_history=history(args.dataset))
    elif args.action=='score':
        from experiments.pamf_lora_main.dura_real_gain_r07_input_run import score

        score(args,policy=POLICY,extra=base.EXTRAS)
    else:
        rt=read(args.runtime)
        dataset=rt['dataset']
        if rt['run_id']!=RUNS[dataset]:
            raise ValueError('Unexpected paired-prior run')
        if args.action=='dispatch':
            from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

            run_stages(args.runtime,rt,__spec__.name,select_panel,gpu_index=GPUS[dataset])
        elif args.action=='predict':
            base.predict(rt,fit_contract=expected,receivers=RECEIVERS,counts=COUNTS,choose=choose)
        else:
            fit(rt,smoke=args.action=='smoke')
