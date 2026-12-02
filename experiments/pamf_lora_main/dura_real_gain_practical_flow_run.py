"""Train the source-only Practical flow and separate Clean portion of the native model."""

import argparse
from functools import partial
from pathlib import Path
from time import monotonic

import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_action_crossfit_run as prior
from experiments.pamf_lora_main.dura_real_gain_practical_flow import (
    PHASE_WEIGHT, PRACTICAL_LIMIT, QUADRATURE_WEIGHT, STEPS, PracticalFlowRecovery, source_flow_loss,
)


base, detail, source = prior.base, prior.details, prior.source
RUNS = {'lora': '20261202-phase1-lora-r17-practical-flow-s2026121091-r01',
        'wisig': '20261202-phase1-wisig-r17-practical-flow-s2026121099-r01'}
REPAIR_RUNS = {dataset:name.removesuffix('-r01')+'-r02' for dataset,name in RUNS.items()}
FIT_SEEDS = {'lora': 2026121091, 'wisig': 2026121099}
GPUS = prior.GPUS
MINIMUM_FREE_MIB = {'lora': 10240, 'wisig': 6144}
POLICY, RECEIVERS, COUNTS = prior.POLICY, prior.RECEIVERS, prior.COUNTS
BLOCK, VIEWS, EXTRAS, EPOCHS = prior.BLOCK, prior.VIEWS, prior.EXTRAS, prior.EPOCHS


def expected(d):
    return dict(detail.expected(d), method='practical_two_step_conditional_flow', seed=FIT_SEEDS[d],
                initialization='two_fresh_source_networks', practical_edit_limit=PRACTICAL_LIMIT,
                flow_integration_steps=STEPS, quadrature_weight=QUADRATURE_WEIGHT, flow_phase_weight=PHASE_WEIGHT,
                flow_zero_time_fraction=.25, source_feature_storage='host', flow_source_epochs=EPOCHS)


def archived_contract(dataset):
    proof = expected(dataset)
    proof.pop('flow_integration_steps')
    batch = BLOCK[dataset]
    updates = EPOCHS*((proof['source_U']+batch-1)//batch)
    return dict(proof,flow_steps=updates,clean_steps=updates,optimizer_updates=2*updates)


def reuse_source_fit(rt):
    dataset = rt['dataset']
    source_root = Path(rt['project'])/'runs'/RUNS[dataset]
    out = Path(rt['run_root'])
    state = read(source_root/'state.json')
    note = (source_root/'predict.log').read_text(encoding='utf-8')
    if (state['status']!='FAILED' or 'Expected fixed legal source fit before prediction' not in note
            or (source_root/'screen.npz').exists()):
        raise ValueError('Expected a frozen source fit with the registered metadata-only failure')
    for name in ('fit.json','model.pt'):
        (out/name).symlink_to((source_root/name).resolve(strict=True))


def step(model, bank, clean, rows, time):
    select = rows.cpu()
    cues, anchor, factor = (x[:2].index_select(1,select).to(base.DEVICE) for x in bank[:3])
    target = clean.index_select(0,select).to(base.DEVICE)
    return source_flow_loss(model.field,cues,anchor,factor,target,time)


def train_flow(model, bank, clean, *, batch, seed, epochs, dataset):
    params = list(model.field.parameters())
    optimizer = torch.optim.AdamW(params,lr=7e-4,weight_decay=1e-4)
    rng = torch.Generator(device=base.DEVICE).manual_seed(seed+1)
    model.field.train()
    metrics,updates = [],0
    for epoch in range(epochs):
        total = torch.zeros((),device=base.DEVICE)
        schedule = torch.randperm(len(clean),generator=rng,device=base.DEVICE).split(batch)
        for rows in schedule:
            time = torch.rand((len(rows),1),generator=rng,device=base.DEVICE)
            time = torch.where(time < .25,0.,(time-.25)/.75)
            loss = step(model,bank,clean,rows,time)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach()
            updates += 1
        metrics.append(float(total)/len(schedule))
        print('PRACTICAL_FLOW_FIT',dataset,epoch+1,updates,metrics[-1],flush=True)
    model.eval()
    return metrics,updates


def fit(rt, *, smoke):
    numerical_policy()
    d,root = rt['dataset'],Path(rt['run_root'])
    t0 = monotonic()
    seed = FIT_SEEDS[d]
    proof = expected(d)
    torch.manual_seed(seed)
    _,_,ids,original,_ = base.bind_source(rt,teacher_factory=lambda *args: None)
    _,waves,_,_ = source.fingerprint.checked_pair_cache(rt,ids,proof)
    per = proof['source_per_session']
    if smoke:
        waves = tuple(w[::per][:3] for w in waves)
    batch = min(BLOCK[d],len(waves[0]))
    model = PracticalFlowRecovery(original,proof['source_anchor']).to(base.DEVICE).eval()
    proof.update(detail.screens.cache_run.calibrate(model,waves,per,batch,smoke=smoke))
    if smoke:
        detail.check_anchor(original,model,waves[1].to(base.DEVICE),d)
    bank,clean = detail.prepare(model,waves,batch,d,cache_device='cpu')
    if not all(bool(values.isfinite().all()) for values in bank):
        raise FloatingPointError('Nonfinite native source fit inputs')
    torch.cuda.synchronize()
    began = monotonic()
    epochs = 1 if smoke else EPOCHS
    clean_losses,clean_steps = prior.train_detail(model,bank,clean,batch,seed,epochs,d)
    flow_started = monotonic()
    flow_losses,flow_steps = train_flow(model,bank,clean,batch=batch,seed=seed,epochs=epochs,dataset=d)
    with torch.no_grad():
        output,local,anchor,dose = model.recover(torch.cat((waves[0][:2],waves[1][:2])).to(base.DEVICE))
        if not all(bool(x.isfinite().all()) for x in (output,local,anchor,dose)) or bool((dose>PRACTICAL_LIMIT+1e-6).any()):
            raise FloatingPointError('Expected finite native shape and a bounded integrated edit')
    torch.cuda.synchronize()
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS',d,flush=True)
        return
    proof.update(parameters=sum(p.numel() for p in model.parameters()),
                 trained_parameters=sum(p.numel() for p in (*model.detail.parameters(),*model.field.parameters())),
                 optimizer_updates=clean_steps+flow_steps,clean_steps=clean_steps,flow_optimizer_updates=flow_steps,
                 source_detail_loss_per_epoch=clean_losses,source_flow_loss_per_epoch=flow_losses,
                 preparation_seconds=began-t0,clean_fit_seconds=flow_started-began,flow_fit_seconds=monotonic()-flow_started,
                 fit_seconds=monotonic()-began,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (root/'model.pt').open('xb') as stream:
        torch.save(dict(model=model.state_dict(),proof=proof),stream)
    write(root/'fit.json',proof)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action',required=True)
    for name in ('dispatch','smoke','fit','predict'):
        sub.add_parser(name).add_argument('runtime',type=Path)
    pub = sub.add_parser('publish')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name,type=Path,required=True)
    pub.add_argument('--dataset',choices=tuple(RUNS),required=True)
    pub.add_argument('--reuse-source-fit',action='store_true')
    args = p.parse_args()
    if args.action=='publish':
        d = args.dataset
        cache = source.registered.coverage.RUNS[d]
        archive = RUNS[d]
        extra = tuple(f'{archive}/{name}' for name in ('fit.json','model.pt','state.json','predict.log'))
        base.publish(args.repo,args.output,args.context,args.ssh_config,d,runner=__spec__.name,
                     runs_by_dataset=REPAIR_RUNS if args.reuse_source_fit else RUNS,panel_history=(prior.screens.RUNS[d],),
                     additional_sources=(f'{cache}/fit.json',f'{cache}/legal-source-pairs.pt')
                     + (extra if args.reuse_source_fit else ()))
        return
    rt = read(args.runtime)
    d = rt['dataset']
    repair = rt['run_id']==REPAIR_RUNS[d]
    if not repair and rt['run_id']!=RUNS[d]:
        raise ValueError('Unexpected conditional Practical flow run')
    if args.action=='dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        stages = ('predict',) if repair else ('smoke','fit','predict')
        run_stages(args.runtime,rt,__spec__.name,prior.panel,gpu_index=GPUS[d],
                   minimum_free_mib=MINIMUM_FREE_MIB[d],stages=stages)
    elif args.action=='predict':
        if repair:
            reuse_source_fit(rt)
        adapt = partial(PracticalFlowRecovery,anchor=expected(d)['source_anchor'])
        base.predict(rt,fit_contract=archived_contract if repair else expected,
                     receivers=RECEIVERS,counts=COUNTS,views=VIEWS,adapt=adapt,
                     routing=detail.ROUTING,screen_anchor='posterior')
    else:
        if repair:
            raise ValueError('Recovery run must only use the frozen fitted weights')
        fit(rt,smoke=args.action=='smoke')


if __name__=='__main__':
    main()
