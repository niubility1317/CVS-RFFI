"""Fit phase-resolved real gains to legal paired source identity cues."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_paired_run as paired
from experiments.pamf_lora_main.dura_real_gain_cue import PACKET_LIMIT, PhaseResolvedRealGain, local_nonlinear_features
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, as_complex
from experiments.pamf_lora_main.dura_real_gain_paired import local_shape_objective
from experiments.pamf_lora_main import dura_real_gain_precision as likelihood


RUNS = {'lora':'20261130-phase1-lora-cue-gain-s2026115313-r01',
        'wisig':'20261130-phase1-wisig-cue-gain-s2026115321-r01'}
RX = {'lora':'rtl_9','wisig':'14-7'}
COUNTS = dict.fromkeys(RUNS,1200)
SEEDS = {'lora':2026115313,'wisig':2026115321}
STEPS = 1200
LORA_PER_RX, WISIG_PER_GROUP = 400, 160
WISIG_EXPOSURES = (*paired.CHANNEL_PRIOR_PANELS, paired.CHANNEL_RUNS['wisig'])
PREDICT_BATCH = {'lora':16, 'wisig':256}
PRECISION_RUNS = {'lora':'20261130-phase1-lora-spectral-likelihood-s2026115361-r01',
                  'wisig':'20261130-phase1-wisig-spectral-likelihood-s2026115369-r01'}
PRECISION_RX = {'lora':'n210_3','wisig':'14-7'}
PRECISION_SEEDS = {'lora':2026115361,'wisig':2026115369}
PRECISION_LORA_PREVIOUS = '20261128-phase1-lora-class-balanced-replicate-s2026114161-r01'
PRECISION_WISIG_EXPOSURES = (*WISIG_EXPOSURES,RUNS['wisig'])
BROAD_RUNS = {'lora':'20261130-phase1-lora-broad-likelihood-s2026115385-r01',
              'wisig':'20261130-phase1-wisig-broad-likelihood-s2026115393-r01'}
BROAD_RX = {'lora':'rtl_5','wisig':'14-7'}
BROAD_SEEDS = {'lora':2026115385,'wisig':2026115393}
BROAD_STEPS, BROAD_WISIG_PER_DOMAIN = 2400, 800
BROAD_LORA_PREVIOUS = '20261128-phase1-lora-broad-balanced-target-s2026114393-r01'
BROAD_WISIG_EXPOSURES = (*PRECISION_WISIG_EXPOSURES,PRECISION_RUNS['wisig'])


def broad_source(rt):
    return rt.get('run_id')==BROAD_RUNS[rt['dataset']]


def spectral_likelihood(rt):
    return rt.get('run_id')==PRECISION_RUNS[rt['dataset']] or broad_source(rt)


def experiment_maps(rt):
    if broad_source(rt):
        return BROAD_RX,BROAD_SEEDS
    if spectral_likelihood(rt):
        return PRECISION_RX,PRECISION_SEEDS
    return RX,SEEDS


def select_panel(rt):
    dataset = rt['dataset']
    precision = spectral_likelihood(rt)
    broad = broad_source(rt)
    receivers,seeds = experiment_maps(rt)
    receiver = receivers[dataset]
    count = COUNTS[dataset]
    seed = seeds[dataset]
    rng = np.random.default_rng(seed)
    if dataset == 'lora':
        pool = np.arange(2000)
        if precision:
            prior = BROAD_LORA_PREVIOUS if broad else PRECISION_LORA_PREVIOUS
            p = read(Path(rt['project'])/'runs'/prior/'panel.json')
            old = frozenset(p['blind_order_indices'])
            if p['receiver']!=receiver or len(old)!=300 or not old<=set(pool):
                raise ValueError('Expected the earlier 300-packet receiver panel')
            pool = pool[~np.isin(pool,tuple(old))]
        rows = dict(blind_order_indices=rng.choice(pool,count,replace=False).tolist())
        if precision:
            rows['excluded_panels'] = [prior]
    else:
        from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

        runs = Path(rt['project'])/'runs'
        ids = np.load(runs/screen.REFERENCE/'physical_ids.npy',allow_pickle=False)
        eligible = receiver_indices(ids,2)
        prior_panels = BROAD_WISIG_EXPOSURES if broad else (PRECISION_WISIG_EXPOSURES if precision else WISIG_EXPOSURES)
        panels = [read(runs/name/'panel.json') for name in prior_panels]
        exposed = {key for panel in panels for key in panel['physical_ids']}
        remaining = eligible[~np.isin(ids[eligible],tuple(exposed))]
        expected = 6000 if broad else (4800 if precision else 3600)
        if any(p['receiver']!=receiver for p in panels) or len(exposed)!=expected or len(remaining)!=24000-expected:
            raise ValueError('Expected the fixed RX14-7 exposure complement')
        selected = rng.choice(remaining,count,replace=False)
        rows = dict(physical_ids=ids[selected].tolist(),reference_indices=selected.tolist(),
                    excluded_panels=list(prior_panels))
    return dict(status='FIXED_BEFORE_PREDICTION',dataset=dataset,receiver=receiver,count=count,
                seed=seed,historic_exposure=True,**rows)


def lora_fit_paths(rt, rng, *, smoke, unique_per_rx=None, strong_seed=None, views=1):
    from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot
    from experiments.pamf_lora_main.dura_real_gain_paired_lora import aperture_frontend
    from experiments.pamf_lora_main.w24_native_dura import capture_scale

    joint, _, source_rt, contract, _, _, prior, physical = boot(rt,load_reader=False)
    packets, rx, _, _ = joint.source_role(Path(source_rt['source_root']),contract,'U_s')
    broad = broad_source(rt) or unique_per_rx is not None
    count = 1 if smoke else (unique_per_rx or (BROAD_STEPS if broad else LORA_PER_RX))
    groups = [rng.choice(np.flatnonzero(rx==r),count,replace=False) for r in joint.SOURCE]
    reader = joint.load_classifier(source_rt,contract,DEVICE).eval().requires_grad_(False)
    tracker, generic = aperture_frontend(rt)
    precision = spectral_likelihood(rt) or strong_seed is not None
    seed = experiment_maps(rt)[1]['lora'] if strong_seed is None else strong_seed
    aug = torch.Generator(device=DEVICE).manual_seed(seed+7)
    if precision:
        from experiments.pamf_lora_main.w24_strong_source import PassbandMatchedNoise, StrongSourceMix

        strong_rng = torch.Generator(device=DEVICE).manual_seed(seed+19)
        generic = StrongSourceMix(generic,strong_rng,DEVICE,enabled=True,noise_shape=PassbandMatchedNoise(tracker,strong_rng))
    prior.model.eval().requires_grad_(False)
    physical.eval().requires_grad_(True)

    def batch(step, *, clean_only=False):
        if clean_only:
            if not broad:
                raise ValueError('Clean batching requires the fixed source schedule')
            schedule = np.asarray(step)-1
            rows = np.stack([pool[schedule] for pool in groups],axis=-1).reshape(-1)
        else:
            rows = [int(pool[step-1]) for pool in groups] if broad else [rng.choice(pool) for pool in groups]
        raw = as_complex(packets[rows])
        clean = raw / capture_scale(raw)
        if clean_only:
            return clean
        prepared = clean.unflatten(-1,(8,1024))
        return (clean,*(generic(prepared,aug).flatten(1) for _ in range(views)))

    def aperture(wave):
        return joint.normalize_aperture(tracker.aperture(wave))[0]

    return physical,prior.model,physical.coarse,batch,aperture,reader,joint,count*len(groups),len(groups)


def wisig_fit_paths(rt, rng, *, smoke):
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

    source, allowed, anchor, physical, reader = wisig_paths(rt,uncompressed_anchor=True,train_coarse=True)
    if reader is not None:
        raise ValueError('WiSig fit uses source IQ alone')
    seed = experiment_maps(rt)[1]['wisig']
    if broad_source(rt):
        return wisig_broad_batches(rt,source,allowed,anchor,physical,rng,smoke=smoke)
    clean, views, groups = paired.source_views(rt,source,allowed,seed,smoke=smoke,
                                             wisig_per_domain=WISIG_PER_GROUP)
    pools = [np.flatnonzero(groups==k) for k in np.unique(groups)]

    def batch(step):
        rows = [rng.choice(pool) for pool in pools]
        return as_complex(clean[rows]),as_complex(views[(step-1)%len(views)][rows])

    return physical,anchor,physical.r17.frozen.coarse,batch,None,None,None,len(clean),len(pools)


def wisig_source_positions(rt,source,allowed,rng,*,count):
    from experiments.pamf_lora_main.dura_real_gain_fit import WISIG_CACHE

    project = Path(rt['project'])
    meta = project/'runs'/WISIG_CACHE/'cache/train'
    rx = np.load(meta/'rx.npy',mmap_mode='r',allow_pickle=False)
    day = np.load(meta/'day.npy',mmap_mode='r',allow_pickle=False)
    if rx.shape!=day.shape or rx.shape!=(len(source),):
        raise ValueError('Expected source receiver/day order')
    pools = [allowed[(rx[allowed]==r)&(day[allowed]==d)] for r in (1,3,4,6,8) for d in (1,2,3)]
    indices = np.concatenate([rng.choice(p,count,replace=False) for p in pools])
    return indices,len(pools)


def wisig_routed_source(rt,source,allowed,rng,*,count,namespace,parallel=None):
    from experiments.pamf_lora_main.dura_real_gain_multiview_source import SOURCE_SCENES,source_routed_view

    indices,groups = wisig_source_positions(rt,source,allowed,rng,count=count)
    routes = np.arange(len(indices)) % len(SOURCE_SCENES)
    if parallel is None:
        parallel = count >= 96
    archive_code = Path(rt['frozen_sources']['G'])/'code' if parallel else None
    observed = source_routed_view(Path(rt['project']),source,indices,routes,namespace=namespace,
                                  archive_code=archive_code)
    return as_complex(source[indices]),as_complex(observed),groups


def wisig_broad_batches(rt,source,allowed,anchor,physical,rng,*,smoke,per_domain=BROAD_WISIG_PER_DOMAIN,
                        steps=BROAD_STEPS,namespace='wisig-broad-likelihood-2450-source-v1'):
    count = 1 if smoke else per_domain
    clean,received,groups = wisig_routed_source(rt,source,allowed,rng,count=count,namespace=namespace)
    frozen_base = source_anchor_cache(anchor, clean)
    visits = 1 if smoke else steps//count
    order = np.stack([np.concatenate([rng.permutation(count) for _ in range(visits)])+count*i
                      for i in range(groups)],axis=1)

    def batch(step, *, with_anchor=False):
        rows = torch.tensor(order[step-1].tolist(),device=DEVICE,dtype=torch.long)
        clean_batch,received_batch = clean.index_select(0,rows),received.index_select(0,rows)
        if with_anchor:
            base = frozen_base(rows,clean_batch,received_batch,populate=step<=count)
            return clean_batch,received_batch,base
        return clean_batch,received_batch

    return physical,anchor,physical.r17.frozen.coarse,batch,None,None,None,len(clean),groups


def source_anchor_cache(anchor, source):
    """Remember the frozen R17 outputs for unchanged source pairs across visits."""
    received_base,clean_base = torch.empty_like(source),torch.empty_like(source)

    @torch.no_grad()
    def lookup(rows, clean, received, *, populate):
        if populate:
            bases = anchor(torch.cat((received,clean))).chunk(2)
            received_base.index_copy_(0,rows,bases[0])
            clean_base.index_copy_(0,rows,bases[1])
            return bases
        return received_base.index_select(0,rows),clean_base.index_select(0,rows)

    return lookup


def cue_objective(clean, recovered, proposal, observed_anchor, clean_out, clean_prop, clean_anchor, aperture, reader,
                  *, pack_aperture=True):
    waves = (clean,recovered,proposal,observed_anchor,clean_out,clean_prop,clean_anchor)
    feature_loss = clean.real.new_zeros(())
    if aperture is not None:
        inputs = aperture(torch.cat(waves)).chunk(len(waves)) if pack_aperture else tuple(aperture(w) for w in waves)
        with torch.no_grad():
            clean_feature = reader(inputs[0])[1]
        restored_feature = reader(inputs[1])[1]
        feature_loss = 1. - F.cosine_similarity(restored_feature,clean_feature,dim=-1,eps=1e-6).mean()
        waves = tuple(torch.complex(x[:,:,0],x[:,:,1]).flatten(1) for x in inputs)
    clean,recovered,proposal,observed_anchor,clean_out,clean_prop,clean_anchor = waves
    true_cue = local_nonlinear_features(clean)
    fused_risk = (local_nonlinear_features(recovered)-true_cue).square().mean((1,2))
    anchor_risk = (local_nonlinear_features(observed_anchor)-true_cue).square().mean((1,2))
    physical_risk = (local_nonlinear_features(proposal)-true_cue).square().mean()
    structure = local_shape_objective(clean,recovered,proposal,clean_out,clean_prop,clean_anchor)
    return .5*structure + fused_risk.mean() + .5*(fused_risk-anchor_risk).relu().mean() + .5*physical_risk + 2.*feature_loss


def lora_reused_solve(physical, raw):
    """Reuse the R17 prior's unweighted innovation in its two CG updates."""
    from experiments.pamf_action_restore.models import SCALE
    from experiments.pamf_lora_main.w24_native_dura import capture_scale
    from experiments.pamf_r65_inference.program import reused_map
    from experiments.pamf_restoration.models import complex_iq, pair

    scale = capture_scale(raw)
    received = pair(raw/scale)
    observed = complex_iq(received)
    coarse,action,variance = physical.estimate(received)
    if not bool(torch.isfinite(variance).all() & (variance>0).all()):
        raise ValueError('Positive finite R17 variance required')
    logvar = (variance.log().clamp(-16,4)/8)[:,None,None].expand(-1,1,raw.shape[-1])
    current = coarse
    for core in physical.priors:
        initial = complex_iq(current)
        raw_innovation = action.adjoint(observed-action(initial))
        innovation = pair(raw_innovation)
        innovation = innovation/(innovation.square().mean((1,2),keepdim=True)+1e-6).sqrt()
        prior = coarse + SCALE * core(torch.cat((received,coarse,current,innovation,logvar),dim=1))
        current = pair(reused_map(action,complex_iq(prior),initial,variance[:,None],raw_innovation))
    wave = complex_iq(current)*scale
    if not bool(torch.isfinite(wave).all()):
        raise FloatingPointError('Nonfinite R17 reused solve')
    return wave


def source_loss(gain, physical, anchor, clean, observed, aperture, reader, *, dataset, packed=True, verify=False,
                reuse_solver=False):
    both = torch.cat((observed,clean)) if packed or dataset=='lora' else None
    with torch.no_grad():
        if packed:
            base,clean_base = anchor(both).chunk(2)
        else:
            base,clean_base = anchor(observed),anchor(clean)
    if both is None:
        proposal,clean_prop = physical(observed),physical(clean)
    else:
        proposals = lora_reused_solve(physical,both) if reuse_solver and dataset=='lora' else physical(both)
        proposal,clean_prop = proposals.chunk(2)
    recovered,_ = gain(base,observed,proposal)
    clean_out,_ = gain(clean_base,clean,clean_prop)
    if verify:
        torch.testing.assert_close(recovered,base,rtol=0,atol=0)
    return cue_objective(clean,recovered,proposal,base,clean_out,clean_prop,clean_base,aperture,reader,
                         pack_aperture=packed)


def likelihood_loss(gain,physical,anchor,clean,observed,aperture,reader,*,dataset,verify=False,source_bases=None):
    both = torch.cat((observed,clean))
    if source_bases is None:
        with torch.no_grad():
            source_bases = anchor(both).chunk(2)
    base,clean_base = source_bases
    proposals,fractions = likelihood.posterior(physical,gain,both,dataset)
    proposal,clean_prop = proposals.chunk(2)
    observed_fraction,clean_fraction = (None,None) if fractions is None else fractions.chunk(2)
    recovered,_ = likelihood.precision_output(base,proposal,observed_fraction)
    clean_out,_ = likelihood.precision_output(clean_base,clean_prop,clean_fraction)
    if verify:
        if dataset=='lora':
            torch.testing.assert_close(recovered,base,rtol=0,atol=0)
        else:
            with torch.no_grad():
                torch.testing.assert_close(proposals,physical(both),rtol=3e-4,atol=5e-6)
    return cue_objective(clean,recovered,proposal,base,clean_out,clean_prop,clean_base,aperture,reader)


def fit(rt, *, smoke=False):
    numerical_policy()
    dataset = rt['dataset']
    precision = spectral_likelihood(rt)
    broad = broad_source(rt)
    steps = BROAD_STEPS if broad else STEPS
    seed = experiment_maps(rt)[1][dataset]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    start = monotonic()
    bind = lora_fit_paths if dataset=='lora' else wisig_fit_paths
    physical,anchor,coarse,batch,aperture,reader,joint,count,domains = bind(rt,rng,smoke=smoke)
    gain = (likelihood.SpectralPrecision(anchored=dataset=='lora') if precision else PhaseResolvedRealGain()).to(DEVICE)
    coarse_params = list(coarse.parameters())
    coarse_ids = {id(value) for value in coarse_params}
    remain = [p for p in physical.parameters() if p.requires_grad and id(p) not in coarse_ids]
    optimizer = torch.optim.AdamW([dict(params=coarse_params,lr=2e-6),
                                  dict(params=remain,lr=2e-5),
                                  dict(params=gain.parameters(),lr=2e-4)],weight_decay=1e-4)
    preparation = monotonic()-start
    gain_step = 1 if dataset=='lora' or precision else 2
    cache_source_anchor = broad and dataset=='wisig'
    for step in range(1,(gain_step if smoke else steps)+1):
        source_bases = None
        if cache_source_anchor:
            clean,observed,source_bases = batch(step,with_anchor=True)
        else:
            clean,observed = batch(step)
        if smoke and step==1 and dataset=='lora':
            with torch.no_grad():
                raw = np.asarray(observed.cpu().view(torch.float32).tolist(),dtype=np.float32).view(np.complex64)
                torch.testing.assert_close(aperture(observed),joint.received_aperture(raw,DEVICE),rtol=1e-5,atol=2e-6)
        if precision:
            loss = likelihood_loss(gain,physical,anchor,clean,observed,aperture,reader,dataset=dataset,
                                   verify=step==1,source_bases=source_bases)
        else:
            loss = source_loss(gain,physical,anchor,clean,observed,aperture,reader,dataset=dataset,verify=step==1,
                               reuse_solver=dataset=='lora')
        optimizer.zero_grad(set_to_none=True)
        if not bool(loss.isfinite()):
            raise FloatingPointError('Nonfinite source cue objective')
        loss.backward()
        if step==1 and not all(any(p.grad is not None and bool((p.grad!=0).any()) for p in group)
            for group in (coarse_params,[p for k,p in physical.named_parameters() if 'estimator' in k],
                          [p for k,p in physical.named_parameters() if 'prior' in k])):
            raise ValueError('Expected nonzero source gradients for R02, R07 and R17')
        if step==gain_step and not any(p.grad is not None and bool((p.grad!=0).any()) for p in gain.parameters()):
            raise ValueError('Expected nonzero gradients for the phase-resolved gains')
        norm = torch.nn.utils.clip_grad_norm_([*coarse_params,*remain,*gain.parameters()],1.,error_if_nonfinite=True)
        optimizer.step()
        if step<=2 or step%80==0:
            print('PAIRED_SOURCE_STEP',dataset,step,float(loss.detach()),float(norm),flush=True)
    if smoke:
        print('SOURCE_NO_QUERY_SMOKE_PASS',dataset,flush=True)
        return
    torch.cuda.synchronize()
    params = sum(p.numel() for p in gain.parameters())
    root = Path(rt['run_root'])
    proof = dict(status='SOURCE_FROZEN',dataset=dataset,seed=seed,steps=steps,source_U_count=count,domains=domains,
        target_reads=0,training_F_reads=int(reader is not None),training_TX_reads=0,source_V_reads=0,pseudo_labels=0,
        training_F_forwards=2*steps if reader is not None else 0,
        practical_reads=0 if dataset=='lora' else None,physical_exact_action_reads=0,
        guidance='frozen_E104_source_features' if reader is not None else 'none',
        LoRa_generic_pairs=dataset=='lora',packet_rms_limit=(likelihood.LIMIT if dataset=='lora' else None) if precision else PACKET_LIMIT,
        gain_param_count=params,packed_train_forward=True,reused_cg_innovation=dataset=='lora' or precision,
        physical_param_count=sum(p.numel() for p in physical.parameters()),
        training_param_count=sum(p.numel() for p in (*coarse_params,*remain))+params,
        preparation_seconds=preparation,seconds=monotonic()-start,peak_cuda_bytes=torch.cuda.max_memory_allocated())
    if precision:
        proof.update(gain_model='observation_spectral_likelihood',
                     strong_generic_source=dataset=='lora',
                     direct_posterior=dataset=='wisig')
    if broad:
        proof.update(broad_source=True,unique_source_packets_consumed=count,source_observations_per_packet=1,
                     source_visits_per_packet=1 if dataset=='lora' else BROAD_STEPS//BROAD_WISIG_PER_DOMAIN)
        if cache_source_anchor:
            proof['source_anchor_forward_batches'] = BROAD_WISIG_PER_DOMAIN
    with (root/'model.pt').open('xb') as store:
        torch.save(dict(proof=proof,physical=physical.state_dict(),gain=gain.state_dict()),store)
    write(root/'fit.json',proof)


@torch.no_grad()
def predict(rt):
    dataset,root = rt['dataset'],Path(rt['run_root'])
    precision = spectral_likelihood(rt)
    broad = broad_source(rt)
    steps = BROAD_STEPS if broad else STEPS
    receivers,seeds = experiment_maps(rt)
    checkpoint = torch.load(root/'model.pt',map_location=DEVICE,weights_only=True)
    proof = read(root/'fit.json')
    expected = dict(status='SOURCE_FROZEN',dataset=dataset,steps=steps,seed=seeds[dataset],
        target_reads=0,training_F_reads=int(dataset=='lora'),training_TX_reads=0,source_V_reads=0,pseudo_labels=0,
        training_F_forwards=2*steps if dataset=='lora' else 0,
        physical_exact_action_reads=0,LoRa_generic_pairs=dataset=='lora',
        packet_rms_limit=(likelihood.LIMIT if dataset=='lora' else None) if precision else PACKET_LIMIT)
    if precision:
        expected.update(gain_model='observation_spectral_likelihood',strong_generic_source=dataset=='lora',
                        direct_posterior=dataset=='wisig')
    if broad:
        expected.update(broad_source=True,unique_source_packets_consumed=12000,source_observations_per_packet=1,
                        source_visits_per_packet=1 if dataset=='lora' else BROAD_STEPS//BROAD_WISIG_PER_DOMAIN)
    if dataset=='lora':
        expected['practical_reads']=0
    if checkpoint['proof']!=proof or any(proof.get(k)!=v for k,v in expected.items()):
        raise ValueError('Expected the fixed allowable cue model and source proof')
    if dataset=='lora':
        from experiments.pamf_lora_main.dura_real_gain_paired_lora import lora_paths

        joint,_,source,allowed,anchor,physical,reader = lora_paths(rt,load_reader=True,tensor_frontend=True)
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

        source,allowed,anchor,physical,reader = wisig_paths(rt,load_reader=True,uncompressed_anchor=True)
    physical.load_state_dict(checkpoint['physical'],strict=True)
    physical.eval().requires_grad_(False)
    gain = (likelihood.SpectralPrecision(anchored=dataset=='lora') if precision else PhaseResolvedRealGain())
    gain = gain.to(DEVICE).requires_grad_(False).eval()
    gain.load_state_dict(checkpoint['gain'],strict=True)

    solver = partial(lora_reused_solve,physical) if dataset=='lora' else physical

    def recover(received):
        if precision:
            proposal,fraction = likelihood.posterior(physical,gain,received,dataset)
            return anchor(received),proposal,fraction
        return anchor(received),solver(received),None

    def transform(base,received,proposal,action,*,block):
        if precision:
            return likelihood.precision_output(base,proposal,action)
        return gain(base,received,proposal)

    paths = (joint,source,allowed,reader,recover) if dataset=='lora' else (source,allowed,reader,recover)
    output = screen.predict_views(rt,read(root/'panel.json'),transform=transform,paths=paths,batch_size=PREDICT_BATCH[dataset])
    screen.write_predictions(root,dataset,receivers[dataset],COUNTS[dataset],output)


def publish(repo,output,context,ssh_config,dataset,spectral_likelihood=False,broad_source=False):
    from experiments.pamf_lora_main.publish import release,release_commit
    from experiments.pamf_lora_main.w24_wide_transfer import TRAIN_RUN

    data=read(context)
    rt={k:data[k] for k in ('project','python','frozen_sources')}
    project=PurePosixPath(rt['project'])
    runs,releases=project/'runs',project/'releases'
    run=(BROAD_RUNS if broad_source else (PRECISION_RUNS if spectral_likelihood else RUNS))[dataset]
    full=releases/'20261122-phase1-lora-full-aligned-data-r01-release'
    if dataset=='lora':
        external = [full,runs/LORA_ACTION,runs/LORA_GAIN,releases/f'{LORA_GAIN}-release',releases/f'{TRAIN_RUN}-release']
        if broad_source:
            external.append(runs/BROAD_LORA_PREVIOUS)
        elif spectral_likelihood:
            external.append(runs/PRECISION_LORA_PREVIOUS)
        extras=()
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import source_paths

        panels = BROAD_WISIG_EXPOSURES if broad_source else (PRECISION_WISIG_EXPOSURES if spectral_likelihood else WISIG_EXPOSURES)
        external=source_paths(project)[1:] + [runs/screen.REFERENCE,*(runs/p for p in panels)]
        extras=('tools/r17_activation_factorization.py',)
    rt.update(dataset=dataset,run_id=run,runner=__spec__.name,code_commit=release_commit(repo),
        release_root=str(releases/f'{run}-release'),run_root=str(runs/run),
        native_target_root=str(full/'data/target'),external_releases=list(map(str,external)))
    release(repo,output,rt,ssh_config,archive_extras=extras)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    for stage in ('dispatch','smoke','fit','predict'):
        sub.add_parser(stage).add_argument('runtime',type=Path)
    pub,truth=sub.add_parser('publish'),sub.add_parser('score')
    for k in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+k,type=Path,required=True)
    for k in ('screen','other-screen','output','control-root','historical-root','dataset-root','project'):
        truth.add_argument('--'+k,type=Path,required=k in ('screen','other-screen','output'))
    for command in (pub,truth):
        command.add_argument('--dataset',choices=tuple(RUNS),required=True)
        variants = command.add_mutually_exclusive_group()
        variants.add_argument('--spectral-likelihood',action='store_true')
        variants.add_argument('--broad-source',action='store_true')
    args=parser.parse_args()
    if args.action=='publish':
        fields=vars(args).copy()
        del fields['action']
        publish(**fields)
    elif args.action=='score':
        receivers,seeds = experiment_maps(dict(dataset=args.dataset,
            run_id=(BROAD_RUNS if args.broad_source else (PRECISION_RUNS if args.spectral_likelihood else RUNS))[args.dataset]))
        screen.score(args,receivers=receivers,counts=COUNTS,seeds=seeds)
    else:
        rt=read(args.runtime)
        if rt['run_id'] not in (RUNS[rt['dataset']],PRECISION_RUNS[rt['dataset']],BROAD_RUNS[rt['dataset']]):
            raise ValueError('Unexpected cue fit run')
        if args.action=='dispatch':
            paired.run_stages(args.runtime,rt,__spec__.name,select_panel)
        elif args.action=='predict':
            predict(rt)
        else:
            fit(rt,smoke=args.action=='smoke')
