"""Fit and screen a shared spectral-anchor prior using only registered source IQ."""

import argparse
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_cue_fit as cue
from experiments.pamf_lora_main import dura_real_gain_paired_run as paired
from experiments.pamf_lora_main import dura_real_gain_spectral_prior as prior
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, as_complex


RUNS = {'lora':'20261130-phase1-lora-spectral-anchor-prior-s2026115417-r01',
        'wisig':'20261130-phase1-wisig-spectral-anchor-prior-s2026115429-r01'}
SEEDS = {'lora':2026115417,'wisig':2026115429}
RX = {'lora':'rtl_2','wisig':'14-7'}
COUNTS = dict.fromkeys(RUNS,1200)
STEPS, PER_DOMAIN = 1200,400
LORA_PREVIOUS = '20261128-phase1-lora-spectral-route-replicate-s2026114217-r01'
WISIG_PREVIOUS = (*cue.BROAD_WISIG_EXPOSURES,cue.BROAD_RUNS['wisig'])
NAMESPACE = 'wisig-spectral-anchor-prior-2450-source-v1'


def select_panel(rt, *, receivers=RX, seeds=SEEDS, counts=COUNTS, lora_previous=LORA_PREVIOUS,lora_exposed=300,
                 wisig_previous=WISIG_PREVIOUS, wisig_exposed=7200):
    dataset = rt['dataset']
    runs = Path(rt['project'])/'runs'
    receiver,seed,count = receivers[dataset],seeds[dataset],counts[dataset]
    rng = np.random.default_rng(seed)
    if dataset=='lora':
        panel = read(runs/lora_previous/'panel.json')
        exposed = np.unique(panel['blind_order_indices'])
        if panel['receiver']!=receiver or len(exposed)!=lora_exposed or not ((0<=exposed)&(exposed<2000)).all():
            raise ValueError('Expected the earlier LoRa development panel')
        chosen = rng.choice(np.setdiff1d(np.arange(2000),exposed),count,replace=False)
        selection = dict(blind_order_indices=chosen.tolist(),excluded_panels=[lora_previous])
    else:
        from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

        ids = np.load(runs/screen.REFERENCE/'physical_ids.npy',allow_pickle=False)
        eligible = receiver_indices(ids,2)
        panels = [read(runs/run/'panel.json') for run in wisig_previous]
        exposed = {key for panel in panels for key in panel['physical_ids']}
        remaining = eligible[~np.isin(ids[eligible],tuple(exposed))]
        if (any(panel['receiver']!=receiver for panel in panels) or len(exposed)!=wisig_exposed
                or len(remaining)!=24000-wisig_exposed):
            raise ValueError('Expected the existing disjoint RX14-7 panels')
        chosen = rng.choice(remaining,count,replace=False)
        selection = dict(physical_ids=ids[chosen].tolist(),reference_indices=chosen.tolist(),
                         excluded_panels=list(wisig_previous))
    return dict(status='FIXED_BEFORE_PREDICTION',dataset=dataset,receiver=receiver,count=count,
                seed=seed,historic_exposure=True,**selection)


def source_fit_paths(rt, rng, *, smoke):
    dataset = rt['dataset']
    if dataset=='lora':
        return cue.lora_fit_paths(rt,rng,smoke=smoke,unique_per_rx=STEPS,strong_seed=SEEDS[dataset])
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

    source,allowed,anchor,physical,reader = wisig_paths(rt,uncompressed_anchor=True,train_coarse=True)
    if reader is not None:
        raise ValueError('WiSig restoration training must be classifier-free')
    return cue.wisig_broad_batches(rt,source,allowed,anchor,physical,rng,
                                  smoke=smoke,per_domain=PER_DOMAIN,steps=STEPS,namespace=NAMESPACE)


def expected_proof(dataset):
    lora = dataset=='lora'
    return dict(status='SOURCE_FROZEN',dataset=dataset,seed=SEEDS[dataset],steps=STEPS,source_U_count=6000,
                domains=5 if lora else 15,training_F_reads=int(lora),training_F_forwards=2*STEPS if lora else 0,
                target_reads=0,training_TX_reads=0,pseudo_labels=0,source_V_reads=0,physical_exact_action_reads=0,
                practical_reads=0 if lora else None,source_observations_per_packet=1,source_visits_per_packet=1 if lora else 3,
                prior_strength=prior.STRENGTH[dataset],cached_anchor_batches=0 if lora else PER_DOMAIN,
                method='spectral_anchor_prior')


def fit(rt, *, smoke=False):
    numerical_policy()
    dataset = rt['dataset']
    seed = SEEDS[dataset]
    torch.manual_seed(seed)
    start = monotonic()
    physical,anchor,coarse,batch,aperture,reader,_,count,domains = source_fit_paths(
        rt,np.random.default_rng(seed),smoke=smoke)
    if (reader is not None)!=(dataset=='lora') or (reader is None)!=(aperture is None):
        raise ValueError('Expected only authorized LoRa source E104 guidance')
    spectral = prior.SpectralAnchorPrior(dataset).to(DEVICE)
    coarse_params = list(coarse.parameters())
    coarse_ids = {id(p) for p in coarse_params}
    remainder = [p for p in physical.parameters() if p.requires_grad and id(p) not in coarse_ids]
    gain_params = list(spectral.parameters())
    optimizer = torch.optim.AdamW([dict(params=coarse_params,lr=2e-6),dict(params=remainder,lr=2e-5),
                                  dict(params=gain_params,lr=2e-4)],weight_decay=1e-4)
    preparation = monotonic()-start
    for step in range(1,2 if smoke else STEPS+1):
        if dataset=='lora':
            clean,observed = batch(step)
            with torch.no_grad():
                bases = anchor(torch.cat((observed,clean))).chunk(2)
        else:
            clean,observed,bases = batch(step,with_anchor=True)
        optimizer.zero_grad(set_to_none=True)
        loss = prior.source_loss(physical,spectral,clean,observed,bases,aperture,reader,dataset)
        if not bool(loss.isfinite()):
            raise FloatingPointError('Nonfinite source spectral-anchor loss')
        loss.backward()
        if step==1:
            groups = (coarse_params,[p for k,p in physical.named_parameters() if 'estimator' in k],
                      [p for k,p in physical.named_parameters() if 'prior' in k],gain_params)
            if any(not any(p.grad is not None and bool((p.grad!=0).any()) for p in group) for group in groups):
                raise ValueError('Expected real source gradients through R02, R07, R17 and prior gains')
            if reader is not None and any(p.grad is not None for p in reader.parameters()):
                raise ValueError('The source teacher must remain frozen')
        norm = torch.nn.utils.clip_grad_norm_([*coarse_params,*remainder,*gain_params],1.,error_if_nonfinite=True)
        optimizer.step()
        if step<=2 or step%80==0:
            print('PAIRED_SOURCE_STEP',dataset,step,float(loss.detach()),float(norm),flush=True)
    if smoke:
        print('SOURCE_NO_QUERY_SMOKE_PASS',dataset,flush=True)
        return
    torch.cuda.synchronize()
    proof = expected_proof(dataset)
    if (count,domains)!=(proof['source_U_count'],proof['domains']):
        raise ValueError('Actual source count or grouping differs from the fixed schedule')
    proof.update(physical_param_count=sum(p.numel() for p in physical.parameters()),
                 gain_param_count=sum(p.numel() for p in gain_params),
                 training_param_count=sum(p.numel() for p in (*coarse_params,*remainder,*gain_params)),
                 preparation_seconds=preparation,seconds=monotonic()-start,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated())
    root = Path(rt['run_root'])
    with (root/'model.pt').open('xb') as stream:
        torch.save(dict(proof=proof,physical=physical.state_dict(),spectral=spectral.state_dict()),stream)
    write(root/'fit.json',proof)


@torch.no_grad()
def latency(root,dataset,raw,recover,reader):
    packet = as_complex(raw)
    for _ in range(4):
        reader(recover(packet)[1])
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    g,f = [],[]
    for _ in range(12):
        start = monotonic()
        wave = recover(packet)[1]
        torch.cuda.synchronize()
        g.append(1000*(monotonic()-start))
        reader(wave)
        torch.cuda.synchronize()
        f.append(1000*(monotonic()-start))
    def stats(values):
        return dict(median=float(np.median(values)),p95=float(np.quantile(values,.95)))
    write(root/'source-b1.json',dict(source_only=True,dataset=dataset,trials=12,warmups=4,
          recovery_ms=stats(g),recovery_and_default_head_ms=stats(f),
          peak_cuda_bytes=torch.cuda.max_memory_allocated()))


def predict(rt):
    numerical_policy()
    dataset,root = rt['dataset'],Path(rt['run_root'])
    checkpoint = torch.load(root/'model.pt',map_location=DEVICE,weights_only=True)
    proof = read(root/'fit.json')
    if checkpoint['proof']!=proof or any(proof.get(k)!=v for k,v in expected_proof(dataset).items()):
        raise ValueError('Expected the source-only fixed spectral-anchor prior')
    if dataset=='lora':
        from experiments.pamf_lora_main.dura_real_gain_paired_lora import lora_paths

        joint,_,source,allowed,anchor,physical,reader = lora_paths(rt,load_reader=True,tensor_frontend=True)
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

        source,allowed,anchor,physical,reader = wisig_paths(rt,load_reader=True,uncompressed_anchor=True)
    physical.load_state_dict(checkpoint['physical'],strict=True)
    physical.eval().requires_grad_(False)
    spectral = prior.SpectralAnchorPrior(dataset).to(DEVICE).eval().requires_grad_(False)
    spectral.load_state_dict(checkpoint['spectral'],strict=True)

    def recover(signal):
        base = anchor(signal)
        return base,prior.restore(physical,spectral,signal,base,dataset),None

    def transform(base, received, proposal, action, *, block):
        delta = (proposal-base).abs().square().sum(-1).sqrt()
        scale = base.abs().square().sum(-1).sqrt().clamp_min(1e-8)
        return proposal,(delta/scale).tanh()

    latency(root,dataset,source[allowed[:1]],recover,reader)
    paths = (joint,source,allowed,reader,recover) if dataset=='lora' else (source,allowed,reader,recover)
    output = screen.predict_views(rt,read(root/'panel.json'),transform=transform,
                                  paths=paths,batch_size=cue.PREDICT_BATCH[dataset])
    screen.write_predictions(root,dataset,RX[dataset],COUNTS[dataset],output)


def publish(repo, output, context, ssh_config, dataset):
    from experiments.pamf_lora_main.publish import release, release_commit
    from experiments.pamf_lora_main.w24_wide_transfer import TRAIN_RUN

    data = read(context)
    rt = {k:data[k] for k in ('project','python','frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs,releases = project/'runs',project/'releases'
    full = releases/'20261122-phase1-lora-full-aligned-data-r01-release'
    if dataset=='lora':
        external = [full,runs/LORA_ACTION,runs/LORA_GAIN,releases/f'{LORA_GAIN}-release',
                    releases/f'{TRAIN_RUN}-release',runs/LORA_PREVIOUS/'panel.json']
        extras = ()
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import source_paths

        external = source_paths(project)[1:] + [runs/screen.REFERENCE,*(runs/p/'panel.json' for p in WISIG_PREVIOUS)]
        extras = ('tools/r17_activation_factorization.py',)
    name = RUNS[dataset]
    rt.update(dataset=dataset,run_id=name,runner=__spec__.name,code_commit=release_commit(repo),
              native_target_root=str(full/'data/target'),release_root=str(releases/f'{name}-release'),
              run_root=str(runs/name),external_releases=list(map(str,external)))
    release(repo, output, rt, ssh_config, archive_extras=extras)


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
    args = parser.parse_args()
    if args.action=='publish':
        fields = vars(args).copy()
        del fields['action']
        publish(**fields)
    elif args.action=='score':
        screen.score(args,receivers=RX,counts=COUNTS,seeds=SEEDS)
    else:
        rt = read(args.runtime)
        if rt['run_id']!=RUNS[rt['dataset']]:
            raise ValueError('Unexpected spectral-anchor run')
        if args.action=='dispatch':
            paired.run_stages(args.runtime,rt,__spec__.name,select_panel)
        elif args.action=='predict':
            predict(rt)
        else:
            fit(rt,smoke=args.action=='smoke')
