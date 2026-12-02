"""Train and blind-test the observation-constrained spectral update."""

import argparse
from pathlib import Path, PurePosixPath
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_stage_conditioning_run as source
from experiments.pamf_lora_main import dura_real_gain_timing_refinement_run as previous
from experiments.pamf_lora_main import dura_real_gain_unified_branch_refit as base
from experiments.pamf_lora_main.dura_real_gain_block_projection import RELATIVE_LIMIT, BlockProjectedRecovery, power


RUNS = {'lora': '20261202-phase1-lora-strong-block-project-s2026120831-r02',
        'wisig': '20261202-phase1-wisig-strong-block-project-s2026120839-r02'}
SEEDS = {'lora': 2026120831, 'wisig': 2026120839}
GPUS = {'lora': 1, 'wisig': 7}
MINIMUM_FREE_MIB = {'lora': 8192, 'wisig': 6144}
POLICY = previous.POLICY
COUNTS, RECEIVERS = POLICY['counts'], POLICY['receivers']
EXTRAS = (('global_projection', 'global_projection_'), ('unprojected', 'unprojected_'))
BATCH = {'lora': 8, 'wisig': 30}
PREDICT_BATCH = {'lora': 8, 'wisig': 128}
STEPS = 360


def expected(dataset):
    lora = dataset == 'lora'
    return dict(status='SOURCE_FROZEN', method='strong_anchor_block_projected_real_gain',
                dataset=dataset, seed=SEEDS[dataset], source_U=3840 if lora else 6480,
                source_sessions=5 if lora else 15, source_per_session=768 if lora else 432,
                source_pairs=source.registered.coverage.RUNS[dataset], source_views=2,
                parent=base.PARENT, parent_formal=base.FORMAL_PARENT,
                anchor='inherited_native_real_gain' if lora else 'inherited_R17_posterior',
                anchor_run=base.PARENT,
                F_teacher='W24 E104' if lora else 'Tri-SIG-TIME SSL F0',
                steps=STEPS, train_batch=BATCH[dataset], relative_rms_limit=RELATIVE_LIMIT,
                observation_blocks=2, teacher_soft_distributions=True, hard_pseudolabels=0,
                source_tx_reads=0, source_v_reads=0, target_reads=0, target_statistics_reads=0)


def make_model(rt, original):
    return BlockProjectedRecovery(original, posterior_anchor=rt['dataset'] == 'wisig').to(base.DEVICE).eval()


def packet_mse(output, target):
    return power(output - target).mean(-1) / power(target).mean(-1).clamp_min(1e-8)


def objective(model, teacher, clean, left, right, clean_logits):
    deployed, anchor, proposal, residual, measurement = model.recover(torch.cat((left, right, clean)))
    with torch.no_grad():
        fixed = teacher(anchor)
    actual = teacher(deployed)
    expected = clean_logits.repeat(2, 1)
    risk = base.risk(expected, actual[:len(expected)])
    initial_risk = base.risk(expected, fixed[:len(expected)])
    weighted = (1 + 2 * (-initial_risk).expm1().neg()) * risk
    excess = F.relu(risk - initial_risk)
    keep = base.risk(fixed[len(expected):], actual[len(expected):]).mean()
    edit_clean = packet_mse(deployed[len(expected):], anchor[len(expected):]).mean()

    # Keep the IQ training signal even on a proposal rejected by the deployed half-wise constraint.
    proposal_risk = packet_mse(anchor[:len(expected)] + proposal[:len(expected)], clean.repeat(2, 1))
    change = power(residual - measurement).unflatten(-1, (2, -1)).mean(-1)
    energy = power(residual).unflatten(-1, (2, -1)).mean(-1)
    invalid = F.relu((change - energy) / energy.clamp_min(1e-5)).mean()
    return weighted.mean() + 3 * excess.mean() + 4 * keep + 8 * edit_clean + .12 * proposal_risk.mean() + .1 * invalid


def fit(rt, *, smoke):
    numerical_policy()
    torch.cuda.reset_peak_memory_stats()
    d, root = rt['dataset'], Path(rt['run_root'])
    proof = expected(d)
    torch.manual_seed(proof['seed'])
    t0 = monotonic()
    upstream, data, ids, original, teacher = base.bind_source(rt)
    model = make_model(rt, original)
    batch = 2 if smoke else BATCH[d]
    clean, left, right, logits, _, schedule = source.fingerprint.prepare_cache(
        rt, upstream, data, ids, original, teacher, batch=batch, smoke=smoke, proof=proof)
    if smoke:
        result, anchor, global_update, proposed = model.recover(left, controls=True)
        for wave in (result, global_update, proposed):
            torch.testing.assert_close(wave, anchor, rtol=0, atol=0)
    indices = torch.tensor(schedule.tolist(), device=base.DEVICE, dtype=torch.long)
    params = tuple(model.gain.parameters())
    optimizer = torch.optim.AdamW(params, lr=7e-4, weight_decay=1e-4)
    torch.cuda.synchronize()
    started = monotonic()
    for step, group in enumerate(indices, 1):
        optimizer.zero_grad(set_to_none=True)
        loss = objective(model, teacher, *(x.index_select(0, group) for x in (clean, left, right, logits)))
        if not bool(loss.isfinite()):
            raise FloatingPointError('Nonfinite source projection loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        if step == 1 and not bool(norm > 0):
            raise ValueError('Expected a nonzero gain gradient from the lawful source pair')
        optimizer.step()
        if step == 1 or step % 60 == 0:
            print('BLOCK_PROJECT_STEP', d, step, float(loss.detach()), float(norm), flush=True)
    if smoke:
        print('REAL_SOURCE_NO_QUERY_SMOKE_PASS', d, flush=True)
        return
    torch.cuda.synchronize()
    proof.update(parameters=sum(p.numel() for p in model.parameters()),
                 trained_parameters=sum(p.numel() for p in params), preparation_seconds=started-t0,
                 fit_seconds=monotonic()-started, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    with (root/'model.pt').open('xb') as stream:
        torch.save(dict(gain=model.gain.state_dict(), proof=proof), stream)
    write(root/'fit.json', proof)


@torch.no_grad()
def predict(rt):
    numerical_policy()
    d, root = rt['dataset'], Path(rt['run_root'])
    fit_proof = read(root/'fit.json')
    checkpoint = torch.load(root/'model.pt', map_location='cpu', weights_only=True)
    if checkpoint['proof'] != fit_proof or any(fit_proof.get(k) != v for k, v in expected(d).items()):
        raise ValueError('Expected frozen source gain and matching data contracts')
    upstream, data, ids, original, teacher = base.bind_source(rt)
    # The checkpoint loader must install the pinned dependency tree before screen helpers import it.
    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen

    model = make_model(rt, original)
    model.gain.load_state_dict(checkpoint['gain'], strict=True)

    def classify(raw):
        received = upstream.joint.as_complex(raw)
        out, anchor, global_update, proposed = model.recover(received, controls=True)
        scores = teacher(torch.cat((out, anchor, global_update, proposed)))
        if not bool(scores.isfinite().all()):
            raise FloatingPointError('Expected finite frozen reader output')
        a, b, c, e = np.from_dlpack(scores.argmax(1).to(torch.int16).reshape(4, len(received)).cpu())
        dose = ((out-anchor).norm(dim=-1) / anchor.norm(dim=-1).clamp_min(1e-8)).tanh()
        dose = np.from_dlpack(dose.cpu())
        return a, b, dose, c, e

    sample = upstream.joint.source_io.packet_arrays(data, ids[:2], d)
    if classify(sample)[0].shape != (2,):
        raise ValueError('Expected real source native no-query prediction')
    from experiments.pamf_lora_main.dura_real_gain_spectral_prior_run import latency

    latency(root, d, sample[:1], lambda x: (None, model.recover(x)[0]), teacher)
    print('SOURCE_NO_QUERY_SMOKE_PASS', d, flush=True)
    fixed_panel, batch = read(root/'panel.json'), PREDICT_BATCH[d]
    if d == 'lora':
        from experiments.pamf_lora_main import w24_joint_pamf

        views = screen.lora_observations(rt, fixed_panel, w24_joint_pamf, batch_size=batch)
    else:
        views = ((view, (waves[i:i+batch] for i in range(0, len(waves), batch)))
                 for view, waves in screen.wisig_observations(rt, fixed_panel))
    result = {}
    for view, batches in views:
        screen.store_view(result, view, batches, classify, auxiliary=tuple(prefix for _, prefix in EXTRAS))
    screen.write_predictions(root, d, RECEIVERS[d], COUNTS[d], result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'smoke', 'fit', 'predict'):
        sub.add_parser(action).add_argument('runtime', type=Path)
    pub = sub.add_parser('publish')
    for arg in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+arg, type=Path, required=True)
    pub.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        d = args.dataset
        cache = PurePosixPath(source.registered.coverage.RUNS[d])
        additional = (str(cache/'legal-source-pairs.pt'), str(cache/'fit.json'))
        base.publish(args.repo, args.output, args.context, args.ssh_config, d, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(previous.previous.WORST_RUNS[d],),
                     additional_sources=additional)
        return
    rt = read(args.runtime)
    d = rt['dataset']
    if rt['run_id'] != RUNS[d]:
        raise ValueError('Unexpected block projection run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, previous.panel, gpu_index=GPUS[d],
                   minimum_free_mib=MINIMUM_FREE_MIB[d])
    elif args.action == 'predict':
        predict(rt)
    else:
        fit(rt, smoke=args.action == 'smoke')


if __name__ == '__main__':
    main()
