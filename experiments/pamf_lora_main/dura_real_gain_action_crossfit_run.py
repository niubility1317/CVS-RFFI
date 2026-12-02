"""Fit source-only detail and action reliability before a fixed Practical screen."""

import argparse
from functools import partial
from pathlib import Path
from time import monotonic

import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_lifted_detail_run as details
from experiments.pamf_lora_main import dura_real_gain_split_detail_run as screens
from experiments.pamf_lora_main.dura_real_gain_action_crossfit import (
    ACTION_LIMIT, EDIT_LIMIT, RIDGE, TAPS, TILES, CrossfitActionRecovery, paired_fit_stats,
)


base, source = details.base, details.source
RUNS = {'lora': '20261202-phase1-lora-r17-action-crossfit-s2026121071-r02',
        'wisig': '20261202-phase1-wisig-r17-action-crossfit-s2026121079-r01'}
FIT_SEEDS = {'lora': 2026121071, 'wisig': 2026121079}
GPUS = {'lora': (3,0,5,7,6), 'wisig': 1}
MINIMUM_FREE_MIB = details.MINIMUM_FREE_MIB
POLICY, RECEIVERS, COUNTS = screens.POLICY, screens.RECEIVERS, screens.COUNTS
BLOCK, VIEWS, EXTRAS, EPOCHS = details.BLOCK, details.VIEWS, details.EXTRAS, details.EPOCHS


def panel(rt):
    d = rt['dataset']
    previous = read(Path(rt['project'])/'runs'/screens.RUNS[d]/'panel.json')
    required = dict(dataset=d, status='FIXED_BEFORE_PREDICTION', receiver=RECEIVERS[d], count=COUNTS[d],
                    seed=POLICY['seeds'][d], historic_exposure=True, historical_receiver_fully_screened=True)
    if any(previous.get(key) != value for key, value in required.items()):
        raise ValueError('Expected the registered complementary Practical risk panel')
    return previous


def expected(d):
    return dict(details.expected(d), method='crossfit_observation_action_with_lifted_clean', seed=FIT_SEEDS[d],
                initialization='fresh_joint_source_detail', action_taps=list(TAPS), action_groups=TILES,
                action_ridge=RIDGE, action_coefficient_l1_limit=ACTION_LIMIT,
                practical_edit_limit=EDIT_LIMIT, practical_lora_phase_invariant=True,
                action_shrinkage_fit='nonnegative_paired_ridge_direction')


@torch.no_grad()
def prepare(model, waves, batch, dataset):
    clean, left, right = waves
    n = len(clean)
    bank = None
    stats = torch.zeros(2, device=base.DEVICE, dtype=torch.float64)
    for i in range(0,n,batch):
        j = min(i+batch,n)
        c, a, b = (w[i:j].to(base.DEVICE) for w in (clean,left,right))
        values, edits, targets = model.source_cues(torch.cat((a,b,c)),c.repeat(3,1))
        if not all(bool(x.isfinite().all()) for x in (*values, edits, targets)):
            raise FloatingPointError('Nonfinite batch of legal source detail or action cues')
        if bank is None:
            bank = tuple(torch.empty((3,n,*x.shape[1:]),dtype=x.dtype,device='cpu') for x in values)
        for cached, value in zip(bank,values,strict=True):
            cached[:,i:j].copy_(value.unflatten(0,(3,j-i)))
        edit_a,edit_b,_ = edits.chunk(3)
        target_a,target_b,_ = targets.chunk(3)
        stats += torch.stack(paired_fit_stats(edit_a,edit_b,target_a,target_b))
        if not i or j % 960 == 0 or j == n:
            print('ACTION_CROSSFIT_SOURCE_STATS',dataset,j,n,flush=True)
    return bank,clean,stats


def train_detail(model, bank, clean, batch, seed, epochs, dataset):
    parameters = list(model.detail.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=6e-4, weight_decay=1e-4)
    generator = torch.Generator(device=base.DEVICE).manual_seed(seed)
    model.detail.train()
    losses, updates = [], 0
    for epoch in range(epochs):
        schedule = torch.randperm(len(clean),generator=generator,device=base.DEVICE).split(batch)
        total = torch.zeros((),device=base.DEVICE)
        for rows in schedule:
            on_host = rows.cpu()
            batch_cues = tuple(x.index_select(1,on_host).flatten(0,1).to(base.DEVICE) for x in bank)
            anchor = batch_cues[1].unflatten(0,(3,len(rows)))
            output = model.correct(*batch_cues).unflatten(0,(3,len(rows)))
            loss = details.source_loss(output,clean.index_select(0,on_host).to(base.DEVICE),anchor)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters,1.,error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach()
            updates += 1
        losses.append(float(total) / len(schedule))
        print('ACTION_CROSSFIT_SOURCE_FIT',dataset,epoch+1,updates,losses[-1],flush=True)
    model.eval()
    return losses,updates


def fit(rt, *, smoke):
    numerical_policy()
    d,root = rt['dataset'],Path(rt['run_root'])
    proof = expected(d)
    start = monotonic()
    seed = FIT_SEEDS[d]
    torch.manual_seed(seed)
    _,_,ids,original,_ = base.bind_source(rt,teacher_factory=lambda *args: None)
    _,waves,_,_ = source.fingerprint.checked_pair_cache(rt,ids,proof)
    per = proof['source_per_session']
    if smoke:
        waves = tuple(x[::per][:3] for x in waves)
    batch = min(BLOCK[d],len(waves[0]))
    model = CrossfitActionRecovery(original,proof['source_anchor']).to(base.DEVICE).eval()
    proof.update(details.screens.cache_run.calibrate(model,waves,per,batch,smoke=smoke))
    if smoke:
        details.check_anchor(original,model,waves[1].to(base.DEVICE),d)
    bank,clean,stats = prepare(model,waves,batch,d)
    if not bool(stats.isfinite().all()):
        raise FloatingPointError('Nonfinite legal source action statistics')
    model.action_shrinkage.copy_((stats[0]/stats[1].clamp_min(1e-12)).clamp(0.,1.))
    torch.cuda.synchronize()
    began = monotonic()
    losses,updates = train_detail(model,bank,clean,batch,seed,1 if smoke else EPOCHS,d)
    with torch.no_grad():
        sample = torch.cat((waves[0][:2],waves[1][:2])).to(base.DEVICE)
        output,local,anchor,dose = model.recover(sample)
        if not all(bool(x.isfinite().all()) for x in (output,local,anchor,dose)) or bool((dose > EDIT_LIMIT+1e-6).any()):
            raise FloatingPointError('Expected valid native IQ within the reported edit cap')
    torch.cuda.synchronize()
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS',d,flush=True)
        return
    proof.update(parameters=sum(p.numel() for p in model.parameters())+1,
                 trained_parameters=sum(p.numel() for p in model.detail.parameters())+1,
                 optimizer_updates=updates,source_detail_loss_per_epoch=losses,
                 source_feature_storage='host',
                 action_shrinkage=float(model.action_shrinkage),preparation_seconds=began-start,
                 fit_seconds=monotonic()-began,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (root/'model.pt').open('xb') as stream:
        torch.save(dict(model=model.state_dict(),proof=proof),stream)
    write(root/'fit.json',proof)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='action',required=True)
    for name in ('dispatch','smoke','fit','predict'):
        sub.add_parser(name).add_argument('runtime',type=Path)
    publish = sub.add_parser('publish')
    for name in ('repo','output','context','ssh-config'):
        publish.add_argument('--'+name,type=Path,required=True)
    publish.add_argument('--dataset',choices=tuple(RUNS),required=True)
    args = p.parse_args()
    if args.action=='publish':
        d = args.dataset
        cache = source.registered.coverage.RUNS[d]
        base.publish(args.repo,args.output,args.context,args.ssh_config,d,runner=__spec__.name,
                     runs_by_dataset=RUNS,panel_history=(screens.RUNS[d],),
                     additional_sources=(f'{cache}/fit.json',f'{cache}/legal-source-pairs.pt'))
        return
    rt = read(args.runtime)
    d = rt['dataset']
    if rt['run_id'] != RUNS[d]:
        raise ValueError('Unexpected cross-fitted R07 action run')
    if args.action=='dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime,rt,__spec__.name,panel,gpu_index=GPUS[d],minimum_free_mib=MINIMUM_FREE_MIB[d])
    elif args.action=='predict':
        adapt = partial(CrossfitActionRecovery,anchor=expected(d)['source_anchor'])
        base.predict(rt,fit_contract=expected,receivers=RECEIVERS,counts=COUNTS,views=VIEWS,adapt=adapt,
                     routing=details.ROUTING,screen_anchor='posterior')
    else:
        fit(rt,smoke=args.action=='smoke')


if __name__=='__main__':
    main()
