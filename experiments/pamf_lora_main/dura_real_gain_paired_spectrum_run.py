"""Fit a DURA-guided spectral ridge on legal source IQ and evaluate it with frozen defaults."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath
from time import monotonic

import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_stage_conditioning_run as source
from experiments.pamf_lora_main import dura_real_gain_timing_refinement_run as panels
from experiments.pamf_lora_main.dura_real_gain_paired_spectrum import (
    BANDS,
    BLOCKS,
    CLEAN_WEIGHT,
    DIRECTIONS,
    EDIT_LIMIT,
    PAIR_WEIGHT,
    RIDGE,
    PairedSpectrumRecovery,
    paired_terms,
    solve_gains,
    spectral_blocks,
)


base = source.base
RUNS = {'lora': '20261202-phase1-lora-r17-paired-spectrum-s2026120951-r01',
        'wisig': '20261202-phase1-wisig-r17-paired-spectrum-s2026120959-r01'}
GPUS = {'lora': 3, 'wisig': 7}
MINIMUM_FREE_MIB = {'lora': 8192, 'wisig': 6144}
POLICY = panels.POLICY
RECEIVERS, COUNTS = POLICY['receivers'], POLICY['counts']
VIEWS = ('clean', 'practical_low_urban')
EXTRAS = (('refit_local', 'refit_local_'),)
BLOCK = {'lora': 24, 'wisig': 96}


def expected(d):
    coverage = source.registered.coverage
    count, per = coverage.SESSION_COUNTS[d], coverage.PER_SESSION[d]
    return dict(status='SOURCE_FROZEN',method='paired_observed_spectral_ridge',dataset=d,
                source_sessions=count,source_per_session=per,fit_batch=BLOCK[d],
                source_U=count*per,source_pairs_run=coverage.RUNS[d],source_views=2,
                parent=base.PARENT,parent_formal=base.FORMAL_PARENT,
                source_anchor=source.registered.projected.ANCHORS[d], frozen_R02_R07=True,
                frozen_original_R17=True,fit_solver='real_ridge_normal_equations',optimizer_updates=0,
                bands=BANDS,blocks=BLOCKS,directions=DIRECTIONS,ridge=RIDGE,pair_weight=PAIR_WEIGHT,
                clean_weight=CLEAN_WEIGHT,relative_edit_limit=EDIT_LIMIT,
                source_tx_reads=0,source_v_reads=0,target_reads=0,target_statistics_reads=0,
                hard_pseudolabels=0,teacher_used_for_fit=False)


@torch.no_grad()
def calibrate(model, waves, per, block, *, smoke):
    scores = []
    for view in waves:
        scores.append(torch.cat([model.source_severity(x.to(base.DEVICE)) for x in view.split(block)]))
    clean, left, right = scores
    grouped = clean.reshape(-1, 1 if smoke else per)
    limit = torch.quantile(grouped,.99,dim=1).max()
    width = (torch.cat((left,right)).median() - limit).clamp_min(.3)
    model.clean_limit.copy_(limit)
    model.width.copy_(width)
    return dict(source_clean_severity_limit=float(limit),source_severity_width=float(width),
                source_practical_severity_median=float(torch.cat((left,right)).median()))


@torch.no_grad()
def fit(rt, *, smoke):
    numerical_policy()
    d, root = rt['dataset'], Path(rt['run_root'])
    proof = expected(d)
    t0 = monotonic()
    _, _, ids, inherited, _ = base.bind_source(rt, teacher_factory=lambda *args: None)
    _, waves, _, _ = source.fingerprint.checked_pair_cache(rt,ids,proof)
    per = proof['source_per_session']
    if smoke:
        waves = tuple(x[::per][:3] for x in waves)
    model = PairedSpectrumRecovery(inherited,proof['source_anchor']).to(base.DEVICE).eval()
    batch = min(BLOCK[d],len(waves[0]))
    proof.update(calibrate(model,waves,per,batch,smoke=smoke))
    if smoke:
        # Zero gains must return the registered native real-gain or R17 anchor.
        example = waves[1].to(base.DEVICE)
        _, local, posterior, _ = base.native_parts(inherited,example,d)
        target = local if d=='lora' else posterior
        torch.testing.assert_close(model.recover(example)[0],target,rtol=3e-4,atol=1e-5)
    torch.cuda.synchronize()
    started = monotonic()
    gram = torch.zeros(BLOCKS,BANDS,DIRECTIONS,DIRECTIONS,device=base.DEVICE,dtype=torch.float64)
    rhs = torch.zeros(BLOCKS,BANDS,DIRECTIONS,device=base.DEVICE,dtype=torch.float64)
    clean, left, right = waves
    for begin in range(0,len(clean),batch):
        c, a, b = (x[begin:begin+batch].to(base.DEVICE) for x in (clean,left,right))
        first, _, x = model.cues(a)
        second, _, y = model.cues(b)
        _, _, z = model.cues(c)
        weight = c.abs().square().mean(-1).clamp_min(1e-8).rsqrt()
        target_a, target_b = spectral_blocks(torch.stack((c-first,c-second),dim=1)).unbind(-1)
        factor = weight[:,None,None,None,None]
        matrices, covariances = paired_terms(x*factor[...,None],y*factor[...,None],z*factor[...,None],
                                             target_a*factor,target_b*factor)
        gram += matrices
        rhs += covariances
        if begin==0 or (begin+batch)%960==0 or begin+batch>=len(clean):
            print('PAIRED_SPECTRUM_FIT',d,min(begin+batch,len(clean)),len(clean),flush=True)
    model.gains.copy_(solve_gains(gram,rhs))
    if not bool(model.gains.isfinite().all()):
        raise FloatingPointError('Nonfinite source-fitted spectral gains')
    example = left[:2].to(base.DEVICE)
    recovered, _, anchor, _ = model.recover(example)
    if not bool(recovered.isfinite().all() and ((recovered-anchor).norm(dim=-1)
                 <= EDIT_LIMIT*anchor.norm(dim=-1)+1e-5).all()):
        raise ValueError('Expected finite native IQ within its registered edit bound')
    torch.cuda.synchronize()
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS',d,flush=True)
        return
    proof.update(parameters=sum(p.numel() for p in model.parameters())+model.gains.numel(),
                 trained_parameters=model.gains.numel(),preparation_seconds=started-t0,
                 fit_seconds=monotonic()-started,peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                 source_gain_median_abs=float(model.gains.abs().median()))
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
    args = p.parse_args()
    if args.action=='publish':
        d = args.dataset
        cache = PurePosixPath(source.registered.coverage.RUNS[d])
        base.publish(args.repo,args.output,args.context,args.ssh_config,d,runner=__spec__.name,
                     runs_by_dataset=RUNS,panel_history=(panels.previous.WORST_RUNS[d],),
                     additional_sources=(str(cache/'fit.json'),str(cache/'legal-source-pairs.pt')))
        return
    rt = read(args.runtime)
    d = rt['dataset']
    if rt['run_id']!=RUNS[d]:
        raise ValueError('Unexpected paired-spectrum run')
    if args.action=='dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime,rt,__spec__.name,panels.panel,gpu_index=GPUS[d],minimum_free_mib=MINIMUM_FREE_MIB[d])
    elif args.action=='predict':
        anchor = expected(d)['source_anchor']
        base.predict(rt,fit_contract=expected,receivers=RECEIVERS,counts=COUNTS,views=VIEWS,
                     adapt=partial(PairedSpectrumRecovery,anchor=anchor),routing=source.ROUTING,screen_anchor='posterior')
    else:
        fit(rt,smoke=args.action=='smoke')


if __name__=='__main__':
    main()
