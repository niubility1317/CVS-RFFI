"""Train the existing native branches with source-only discrimination and retention."""
import argparse
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_restoration.models import complex_iq, pair


RUNS = {'lora': '20261201-phase1-lora-unified-branch-refit-s2026120261-r01',
        'wisig': '20261201-phase1-wisig-unified-branch-refit-s2026120269-r01'}
SEEDS = {'lora': 2026120261, 'wisig': 2026120269}
RECEIVERS = {'lora': 'rtl_5', 'wisig': '14-7'}
COUNTS = {'lora': 500, 'wisig': 1200}
BATCH = {'lora': 4, 'wisig': 24}
PREDICT_BATCH = {'lora': 8, 'wisig': 128}
STEPS, SOURCE_COUNT = 640, 2560
PARENT = '20261201-phase1-unified-inherited-fusion-source-s2026120171-r02'
FORMAL_PARENT = '20261201-phase1-unified-inherited-routing-formal-s2026120191-r01'
FORMAL_COMMIT = 'fd8b59f799243861894d6cd7381d56fef34d437d'
CACHE = '20261130-phase1-unified-source-fit-cache-s2026113307-r01'
LORA_PANELS = ('20261128-phase1-lora-broad-balanced-target-s2026114393-r01',
               '20261130-phase1-lora-broad-likelihood-s2026115385-r01')
DEVICE = 'cuda:0'
POLICY = dict(receivers=RECEIVERS, counts=COUNTS, seeds=SEEDS)
EXTRAS = (('refit_local', 'refit_local_'), ('refit_posterior', 'refit_posterior_'))


def wisig_history():
    from experiments.pamf_lora_main import dura_real_gain_joint_recovery_run as previous

    return (*previous.WISIG_PREVIOUS, previous.RUNS['wisig'])


def select_panel(rt):
    if rt['dataset'] == 'wisig':
        from experiments.pamf_lora_main import dura_real_gain_spectral_prior_run as panels

        return panels.select_panel(rt, **POLICY, wisig_previous=wisig_history(), wisig_exposed=18000)
    receiver, count, seed = RECEIVERS['lora'], COUNTS['lora'], SEEDS['lora']
    root = Path(rt['project'])/'runs'
    excluded = set()
    for name, size in zip(LORA_PANELS, (300, 1200), strict=True):
        panel = read(root/name/'panel.json')
        ids = set(panel['blind_order_indices'])
        if panel['receiver'] != receiver or len(ids) != size or not ids <= set(range(2000)):
            raise ValueError('Expected the registered RTL-5 development panels')
        excluded.update(ids)
    unused = np.setdiff1d(np.arange(2000), list(excluded))
    if len(unused) != count:
        raise ValueError('Unexpected RTL-5 unused complement')
    return dict(status='FIXED_BEFORE_PREDICTION', dataset='lora', receiver=receiver, count=count, seed=seed,
                blind_order_indices=np.random.default_rng(seed).permutation(unused).tolist(),
                historic_exposure=True, excluded_panels=list(LORA_PANELS))


def upstream(rt):
    from experiments import pamf_lora_main

    archive = Path(rt['project'])/'releases'/f'{FORMAL_PARENT}-release'
    identity = read(archive/'runtime.json')
    if (identity['run_id'] != FORMAL_PARENT or identity['code_commit'] != FORMAL_COMMIT
            or identity['frozen_sources'] != rt['frozen_sources']):
        raise ValueError('Expected the fixed unified recovery implementation and source context')
    modules = str(archive/'experiments/pamf_lora_main')
    if modules not in pamf_lora_main.__path__:
        pamf_lora_main.__path__.insert(0, modules)
    from experiments.pamf_lora_main import unified_inherited_routing_screen as original

    if original.parent.RUN != PARENT or original.parent.cache.RUN != CACHE:
        raise ValueError('Expected the exact unified source checkpoint and source U cache')
    return original


def bind_source(rt, *, teacher_factory=None):
    # Import the archive's dependency tree before loading any current evaluation helpers.
    original = upstream(rt)
    dataset = rt['dataset']
    source, ids, _ = original.joint.window_screen.source_with_spawn_path(rt, dataset)
    model = original.load_model(Path(rt['project']), dataset, DEVICE)
    teacher = (original.joint.source_teacher(rt, dataset) if teacher_factory is None
               else teacher_factory(rt, dataset, DEVICE))
    return original, source, ids, model, teacher


def native_parts(model, raw, dataset, *, routing='raw_protection'):
    width = 8192 if dataset == 'lora' else 256
    if raw.ndim != 2 or raw.shape[1] != width or raw.dtype != torch.complex64 or not len(raw):
        raise ValueError('Expected registered native input')
    provided = pair(raw) if dataset == 'wisig' else raw
    output, local, posterior, weights = model(provided, return_parts=True, routing=routing)
    values = (output, local, posterior)
    if any(v.shape != provided.shape or v.dtype != provided.dtype for v in values):
        raise ValueError('Unified restoration modified its native I/Q interface')
    waves = tuple(complex_iq(v) for v in values) if dataset == 'wisig' else values
    return (*waves, weights)


def risk(ref_logits, current_logits):
    ref = F.log_softmax(ref_logits.detach(), dim=-1)
    actual = F.log_softmax(current_logits, dim=-1)
    return (ref.exp()*(ref-actual)).sum(-1)


def smooth_hard_route(probability):
    raw = torch.sigmoid((probability[:, :1]-.90)/.04)
    branches = probability[:, 1:].clamp_min(1e-8)
    return torch.cat((raw, (1-raw)*branches/branches.sum(1, keepdim=True)), dim=1)


@torch.no_grad()
def prepare(model, teacher, observed, clean, clean_logits, batch):
    degraded_scores, clean_ends, clean_scores = [], [], []
    for x, c, target in zip(observed.split(batch), clean.split(batch), clean_logits.split(batch), strict=True):
        parts = model.branches(torch.cat((x, c)))
        left, left_clean, right, right_clean = teacher(torch.cat((parts.local, parts.posterior))).chunk(4)
        degraded_scores.append(torch.stack((risk(target, left), risk(target, right)), dim=1))
        clean_ends.append(torch.stack((parts.local[len(c):], parts.posterior[len(c):]), dim=1))
        clean_scores.append(torch.stack((left_clean, right_clean), dim=1))
    practical, intact, intact_scores = (torch.cat(buf) for buf in (degraded_scores, clean_ends, clean_scores))
    if not all(bool(x.isfinite().all()) for x in (practical, intact, intact_scores)):
        raise FloatingPointError('Nonfinite fixed source branch references')
    clean_teacher_branch = int(practical.mean(0).argmin())
    return practical, intact, intact_scores, clean_teacher_branch


def source_loss(model, teacher, observed, clean, clean_logits, raw_logits, old_risk, clean_ref, clean_branch_logits,
                clean_teacher_branch):
    parts = model.branches(torch.cat((observed, clean)))
    scores = teacher(torch.cat((parts.local, parts.posterior)))
    local, local_clean, posterior, posterior_clean = scores.chunk(4)
    practical = torch.stack((risk(clean_logits, local), risk(clean_logits, posterior)), dim=1)
    # Emphasize harder source packets and penalize regressions against the source parent.
    emphasis = 1.+2.*(-old_risk.clamp_min(0.)).expm1().neg()
    regret = F.relu(practical-old_risk-.02)
    restoration = (emphasis*practical+3.*regret).mean()
    safe_left, safe_right = parts.local[len(clean):], parts.posterior[len(clean):]
    safe = torch.stack((safe_left, safe_right), dim=1)
    power = clean_ref.abs().square().mean(-1).clamp_min(1e-8)
    clean_waves = ((safe-clean_ref).abs().square().mean(-1)/power).mean()
    clean_scores = torch.stack((local_clean, posterior_clean), dim=1)
    protection = risk(clean_branch_logits, clean_scores).mean() + 12.*clean_waves
    # Train routing with measured endpoint risks and the deployed hard-route boundary.
    clean_target = clean_branch_logits[:, clean_teacher_branch]
    practical_options = torch.cat((risk(clean_logits, raw_logits)[:, None], practical), dim=1)
    clean_options = torch.stack(tuple(risk(clean_target, v) for v in (clean_logits, local_clean, posterior_clean)), dim=1)
    routes = smooth_hard_route(model.gate(parts.features.detach()))
    decision = (routes*torch.cat((practical_options, clean_options)).detach()).sum(1).mean()
    return restoration + protection + .5*decision


def expected(dataset):
    return dict(status='SOURCE_FROZEN', method='unified_native_branch_refit', dataset=dataset,
                seed=SEEDS[dataset], steps=STEPS, source_U=SOURCE_COUNT, source_cache=CACHE,
                parent=PARENT, parent_formal=FORMAL_PARENT, prior_frozen=True,
                F_teacher='W24 E104' if dataset=='lora' else 'Tri-SIG-TIME SSL F0',
                teacher_soft_distributions=True, hard_pseudolabels=0, source_tx_reads=0, source_v_reads=0,
                target_reads=0, target_statistics_reads=0, routing='raw_protection')


def fit(rt, *, smoke):
    numerical_policy()
    dataset = rt['dataset']
    seed, batch = SEEDS[dataset], BATCH[dataset]
    t0 = monotonic()
    torch.manual_seed(seed)
    original, _, ids, model, teacher = bind_source(rt)
    fit_ids, _ = original.parent.cache.previous.fit_and_used(np.asarray(ids))
    cache = original.parent.cache
    clean, raw, clean_logits, raw_logits = cache.load_fit(rt, dataset, fit_ids, torch.device(DEVICE))
    if len(fit_ids) != SOURCE_COUNT:
        raise ValueError('Unexpected legal U source count')
    with torch.no_grad():
        check = cache.source_contract(rt, dataset)['readout_batch']
        tested = teacher(torch.cat((clean[:check], raw[:check])))
        torch.testing.assert_close(tested, torch.cat((clean_logits[:check], raw_logits[:check])), rtol=1e-5, atol=1e-5)
        native_parts(model, raw[:batch], dataset)
    if smoke:
        clean, raw, clean_logits, raw_logits = (x[:batch] for x in (clean, raw, clean_logits, raw_logits))
    refs = prepare(model, teacher, raw, clean, clean_logits, check)
    trainables = (model.packet.anchor, model.packet.gain, model.physical.coarse, model.physical.estimator, model.gate)
    rates = (6e-6, 6e-6, 1.2e-5, 1.2e-5, 1.2e-4)
    for module in trainables:
        module.requires_grad_(True)
    adam = torch.optim.AdamW([dict(params=m.parameters(), lr=lr) for m,lr in zip(trainables, rates, strict=True)],
                             weight_decay=1e-4)
    params = [p for g in adam.param_groups for p in g['params']]
    rng = np.random.default_rng(seed)
    n = 1 if smoke else STEPS
    schedule = np.concatenate([rng.permutation(len(raw)) for _ in range((n*batch+len(raw)-1)//len(raw))])
    schedule = torch.tensor(schedule[:n*batch], dtype=torch.long, device=DEVICE).reshape(n, batch)
    torch.cuda.synchronize()
    prepared = monotonic()
    old_risk, intact, intact_scores, clean_anchor = refs
    for step, rows in enumerate(schedule, start=1):
        fields = tuple(x.index_select(0, rows) for x in (raw, clean, clean_logits, raw_logits, old_risk, intact, intact_scores))
        adam.zero_grad(set_to_none=True)
        loss = source_loss(model, teacher, *fields, clean_anchor)
        if not bool(loss.isfinite()):
            raise FloatingPointError('Nonfinite source branch loss')
        loss.backward()
        if step == 1 and any(not any(p.grad is not None and bool(p.grad.abs().any()) for p in m.parameters())
                             for m in trainables):
            raise ValueError('Expected a real source gradient through each selected component')
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        adam.step()
        if step == 1 or step % 40 == 0:
            print('UNIFIED_SOURCE_STEP', dataset, step, float(loss.detach()), float(norm), flush=True)
    if any(p.grad is not None for p in model.physical.priors.parameters()):
        raise ValueError('The inherited R17 priors must stay frozen')
    torch.cuda.synchronize()
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS', dataset, flush=True)
        return
    proof = expected(dataset)
    proof.update(parameters=sum(p.numel() for p in model.parameters()), trained_parameters=sum(p.numel() for p in params),
                 clean_teacher_reference=('local', 'posterior')[clean_anchor], peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                 preparation_seconds=prepared-t0, fit_seconds=monotonic()-prepared)
    root = Path(rt['run_root'])
    with (root/'model.pt').open('xb') as out:
        torch.save(dict(model=model.state_dict(), proof=proof), out)
    write(root/'fit.json', proof)


@torch.no_grad()
def predict(rt, *, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS, choose=None, adapt=None,
            routing='raw_protection', diagnostic=None, screen_anchor=None, views=None):
    numerical_policy()
    if screen_anchor not in (None, 'real_gain', 'posterior'):
        raise ValueError('Expected a registered screen anchor')
    dataset, root = rt['dataset'], Path(rt['run_root'])
    checkpoint = torch.load(root/'model.pt', map_location=DEVICE, weights_only=True)
    proof = read(root/'fit.json')
    if checkpoint['proof'] != proof or any(proof.get(k) != v for k,v in fit_contract(dataset).items()):
        raise ValueError('Expected fixed legal source fit before prediction')
    original, source, ids, base, teacher = bind_source(rt)
    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
    from experiments.pamf_lora_main import dura_real_gain_spectral_prior_run as panels

    views = screen.VIEWS if views is None else views
    as_complex = original.joint.as_complex
    candidate = original.load_model(Path(rt['project']), dataset, DEVICE)
    if adapt is not None:
        candidate = adapt(candidate).to(DEVICE).eval()
    candidate.load_state_dict(checkpoint['model'], strict=True)

    def recover(signal):
        result, local, posterior, weights = native_parts(candidate, signal, dataset, routing=routing)
        if choose is not None:
            result = choose(result, local, posterior, weights, proof)
        return result, local, posterior
    def reader(wave):
        logits = teacher(wave)
        if not bool(logits.isfinite().all()):
            raise FloatingPointError('Nonfinite frozen default-head output')
        return np.from_dlpack(logits.argmax(1).to(torch.int16).cpu())

    def classify(raw):
        signal = as_complex(raw)
        result, local, posterior = recover(signal)
        if screen_anchor is None:
            old = native_parts(base, signal, dataset)[0]
        else:
            old = local if screen_anchor == 'real_gain' else posterior
        if diagnostic is not None:
            posterior = diagnostic[1](candidate, signal)
        logits = reader(torch.cat((result, old, local, posterior))).reshape(4, len(signal))
        dose = ((result-old).norm(dim=-1)/old.norm(dim=-1).clamp_min(1e-8)).tanh()
        return logits[0], logits[1], np.from_dlpack(dose.cpu()), logits[2], logits[3]

    sample = original.joint.source_io.packet_arrays(source, ids[:2], dataset)
    if classify(sample)[0].shape != (2,):
        raise ValueError('Expected real source no-query default-head smoke')
    panels.latency(root, dataset, sample[:1], lambda x: (None, recover(x)[0]), reader)
    print('SOURCE_NO_QUERY_SMOKE_PASS', dataset, flush=True)
    panel = read(root/'panel.json')
    batch = PREDICT_BATCH[dataset]
    if dataset == 'lora':
        from experiments.pamf_lora_main import w24_joint_pamf

        observations = screen.lora_observations(rt, panel, w24_joint_pamf, batch_size=batch, views=views)
    else:
        observations = ((v, (x[i:i+batch] for i in range(0, len(x), batch)))
                        for v,x in screen.wisig_observations(rt, panel, views=views))
    result = {}
    auxiliary = ('refit_local_', 'refit_posterior_' if diagnostic is None else diagnostic[0])
    for view, batches in observations:
        screen.store_view(result, view, batches, classify, auxiliary=auxiliary)
    screen.write_predictions(root, dataset, receivers[dataset], counts[dataset], result, views=views)


def publish(repo, output, context, ssh_config, dataset, *, runner=None, runs_by_dataset=RUNS,
            panel_history=None, additional_sources=()):
    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
    from experiments.pamf_lora_main.publish import release, release_commit

    rt = read(context)
    rt = {key:rt[key] for key in ('project','python','frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    full = releases/'20261122-phase1-lora-full-aligned-data-r01-release'
    scopes = (LORA_PANELS if dataset=='lora' else wisig_history()) if panel_history is None else panel_history
    external = [runs/PARENT/dataset, runs/CACHE/dataset, releases/f'{FORMAL_PARENT}-release',
                *(runs/p/'panel.json' for p in scopes),*(runs/p for p in additional_sources)]
    external.append(full/'data/target' if dataset=='lora' else runs/screen.REFERENCE)
    name = runs_by_dataset[dataset]
    rt.update(dataset=dataset, run_id=name, runner=runner or __spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{name}-release'), run_root=str(runs/name),
              native_target_root=str(full/'data/target'), external_releases=list(map(str,external)))
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch','smoke','fit','predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    pub, truth = sub.add_parser('publish'), sub.add_parser('score')
    for key in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+key, type=Path, required=True)
    for key in ('screen','other-screen','output','control-root','historical-root','dataset-root','project'):
        truth.add_argument('--'+key, type=Path, required=key in ('screen','other-screen','output'))
    for action in (pub, truth):
        action.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        publish(args.repo, args.output, args.context, args.ssh_config, args.dataset)
    elif args.action == 'score':
        from experiments.pamf_lora_main import dura_real_gain_r07_input_run as scoring

        scoring.score(args, policy=POLICY, extra=EXTRAS)
    else:
        rt = read(args.runtime)
        if rt['run_id'] != RUNS[rt['dataset']]:
            raise ValueError('Unexpected unified native branch refit run')
        if args.action == 'dispatch':
            from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

            run_stages(args.runtime, rt, __spec__.name, select_panel)
        elif args.action == 'predict':
            predict(rt)
        else:
            fit(rt, smoke=args.action=='smoke')
