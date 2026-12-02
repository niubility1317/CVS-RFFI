"""Train the shared native prior and real gain with independent source disturbances."""

import argparse
import os
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main import shared_balanced_prior_gain as balanced
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_inline_prior_gain as inline
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex


SEED = 2026120201
RUN = f'20261201-phase1-shared-dualview-prior-gain-s{SEED}-r01'
MODULE = 'experiments.pamf_lora_main.shared_dualview_prior_gain'
SECOND_SIM_SEED = SEED+1
STEPS = inline.STEPS
PANEL = base.ScreenPanel(RUN, 'dualview_prior_gain', SEED+2, 'rtl_8', 1000,
    exclude_wisig_runs=(*balanced.PANEL.exclude_wisig_runs, balanced.RUN),
    wisig_rx='8-8', wisig_blind=7200, comparisons=('ungained_dualview_prior',))


def fixed_proof(dataset):
    return dict(balanced.fixed_proof(dataset), run_id=RUN, seed=SEED,
                second_source_simulation_seed=SECOND_SIM_SEED,
                source_sampling_seed=SEED+3, consistency_weight=.5,
                consistency='stronger frozen anchor guides its weaker independent view at margin > 0.15')


def matching_order(first, second):
    """Return the second view's row indices in the first view's physical order."""
    index = {position: row for row, position in enumerate(second)}
    if len(first)!=len(second) or len(index)!=len(second) or set(first)!=index.keys():
        raise ValueError('Source views need exactly the same unique physical positions')
    return np.fromiter((index[position] for position in first), dtype=np.intp, count=len(first))


def consistency_weights(margin_a, margin_b):
    strongest = torch.maximum(margin_a, margin_b)
    return ((margin_a-margin_b).abs()/.75).clamp(max=1)*(strongest>.15)


def paired_distillation(candidate_a, candidate_b, anchor_a, anchor_b, margin_a, margin_b, *, weights=None):
    stronger_b = margin_b>margin_a
    teacher = torch.where(stronger_b[:, None], anchor_b, anchor_a).detach()
    student = torch.where(stronger_b[:, None], candidate_a, candidate_b)
    divergence = F.kl_div(student.log_softmax(-1), teacher.softmax(-1), reduction='none').sum(-1)
    if weights is None:
        weights = consistency_weights(margin_a, margin_b)
    return (divergence*weights.detach()).mean()


def replay(packets, ids, dataset, prepare, reader, *, encoder=inline.encode,
           second_source_views=inline.native.source_views, include_clean_logits=False, include_features=False):
    count = inline.previous.POOL[dataset]
    clean, observed, quiet, ids_a = inline.native.source_views(
        packets, ids, dataset, count=count, seed=inline.SOURCE_SIM_SEED)
    bank_a = inline.encode_source_pairs(clean, observed, quiet, dataset, prepare, reader,
                                        include_anchor_logits=True, include_clean_logits=include_clean_logits,
                                        encoder=encoder, include_features=include_features)
    del clean, observed, quiet
    clean, observed, quiet, ids_b = second_source_views(
        packets, ids_a, dataset, count=count, seed=SECOND_SIM_SEED)
    order = matching_order(ids_a, ids_b)
    bank_b = inline.encode_source_pairs(clean[order], observed[order], quiet[order], dataset, prepare, reader,
                                        include_anchor_logits=True, include_clean_logits=include_clean_logits,
                                        encoder=encoder, include_features=include_features)
    return bank_a, bank_b, ids_a


def fit(rt, dataset, *, binder=inline.bind_restorer, encoder=inline.encode, proof_factory=fixed_proof,
        pair_policy=None, pair_objective=None, source_forward=None, prior_lr=1e-4,
        second_source_views=inline.native.source_views, decision_objective=None, steps=STEPS, source_probe=None,
        feature_objective=None):
    started = monotonic()
    torch.manual_seed(SEED)
    packets, ids, reader, prepare, model, restore = binder(rt, dataset)
    shape = balanced.check_source_path(packets, ids, dataset, reader, prepare, restore, encoder=encoder)
    print('DUALVIEW_NATIVE_SOURCE_SMOKE', dataset, 'PASS', 'input', shape, 'output', shape, flush=True)
    if feature_objective is not None:
        sample = as_complex(packets[np.asarray(ids[:2])]).requires_grad_(True)
        logits, features = reader(sample, with_features=True)
        if (features.ndim!=2 or features.shape[0]!=len(sample) or not torch.isfinite(features).all()
                or not features.requires_grad):
            raise ValueError('Expected a finite differentiable original per-packet classifier feature')
        contrast = torch.linspace(-1., 1., features.shape[-1], dtype=features.dtype, device=features.device)
        gradient, = torch.autograd.grad((features*contrast).sum(), sample)
        if not (torch.isfinite(gradient).all() and gradient.abs().max()>0.):
            raise ValueError('Expected a nonzero feature gradient to the input IQ')
        with torch.no_grad():
            torch.testing.assert_close(logits.detach(), reader(sample.detach()), atol=2e-6, rtol=2e-6)
        print('DUALVIEW_SOURCE_FEATURE_SMOKE', dataset, tuple(features.shape), 'PASS', flush=True)
    bank_a, bank_b, positions = replay(packets, ids, dataset, prepare, reader, encoder=encoder,
                                      second_source_views=second_source_views,
                                      include_clean_logits=decision_objective is not None,
                                      include_features=feature_objective is not None)
    check_source = (source_probe(rt,dataset,packets,ids,positions,reader,prepare,restore)
                    if source_probe is not None else None)
    label_a, accepted_a, baseline_a, quiet_a = bank_a[-4:]
    label_b, accepted_b, baseline_b, quiet_b = bank_b[-4:]
    pair_accepted = accepted_a & accepted_b & (label_a==label_b)
    pair_quiet = quiet_a | quiet_b
    _, classes, _ = base.ROWS[dataset]
    batch = inline.previous.BATCH[dataset]
    pair_count = batch//4
    draw_count = steps*pair_count
    generator = torch.Generator(device=DEVICE).manual_seed(SEED+3)
    pair_draws, pair_groups = balanced.balanced_draws(label_a, pair_accepted, pair_quiet,
                                                     classes, draw_count, generator)
    single_draws, single_groups = balanced.balanced_draws(label_a, accepted_a, quiet_a,
                                                         classes, draw_count, generator)
    clean_positions = quiet_a.nonzero().flatten()
    quiet_draws = clean_positions[torch.randint(len(clean_positions), (draw_count,),
                                               device=DEVICE, generator=generator)]
    pair_weights = consistency_weights(baseline_a, baseline_b)
    pair_stats = {}
    if pair_policy is not None:
        pair_draws, pair_weights, pair_stats = pair_policy(
            pair_draws, pair_groups, label_a, bank_a[-5], bank_b[-5], baseline_a, baseline_b)
    pairs = pair_draws.reshape(steps, pair_count)
    batches_a = torch.cat((pairs, single_draws.reshape(steps, pair_count),
                           quiet_draws.reshape(steps, pair_count)), dim=1)
    pair_sizes = [len(group) for group in pair_groups]
    print('DUALVIEW_SOURCE_PAIRS_BY_PSEUDO_CLASS', dataset, pair_sizes, flush=True)
    if pair_stats:
        print('DUALVIEW_SOURCE_PAIR_POLICY', dataset, pair_stats, flush=True)

    optimizer = torch.optim.AdamW(
        [{'params':model.prior.parameters(),'lr':prior_lr},
         {'params':model.gain.parameters(),'lr':3e-4}], weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps, eta_min=1e-5)
    for step, (rows_a, rows_b) in enumerate(zip(batches_a, pairs, strict=True), start=1):
        *terms, kernel, main, image, clean, anchors, label, accepted, baseline, quiet = (
            torch.cat((a[rows_a], b[rows_b])) for a, b in zip(bank_a, bank_b, strict=True))
        if decision_objective is not None:
            clean_teacher, *terms = terms
        if feature_objective is not None:
            clean_features, anchor_features, *terms = terms
        action = Action(kernel, main, image)
        if source_forward is None:
            restored = restore(*terms, action)
        else:
            restored, source_loss = source_forward(model, clean, *terms, action)
        if feature_objective is None:
            logits = reader(restored)
        else:
            logits, restored_features = reader(restored, with_features=True)
        first = slice(0, pair_count)
        second = slice(-pair_count, None)
        if pair_objective is None:
            consistency = paired_distillation(logits[first], logits[second], anchors[first], anchors[second],
                                              baseline[first], baseline[second], weights=pair_weights[rows_b])
        else:
            consistency = pair_objective(logits[first], logits[second], label[first],
                                         baseline[first], baseline[second], pair_weights[rows_b])
        risk = balanced.paired_source_loss(logits, restored, terms[0], clean, label, accepted, baseline, quiet)
        loss = risk+.5*consistency
        if source_forward is not None:
            loss = loss+source_loss
        if decision_objective is not None:
            decision_loss = decision_objective(logits, clean_teacher, anchors, label, accepted, baseline, quiet)
            loss = loss+decision_loss
        if feature_objective is not None:
            feature_loss = feature_objective(restored_features, clean_features, anchor_features,
                                             label, accepted, baseline, classes)
            loss = loss+feature_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        prior_norm = torch.nn.utils.clip_grad_norm_(model.prior.parameters(), 1., error_if_nonfinite=True)
        gain_norm = torch.nn.utils.clip_grad_norm_(model.gain.parameters(), 1., error_if_nonfinite=True)
        if not torch.isfinite(loss) or (step==1 and not bool(prior_norm>0 and gain_norm>0)):
            raise FloatingPointError('Expected finite nonzero first-stage gradients')
        optimizer.step()
        schedule.step()
        if step==1 or step%100==0:
            print('DUALVIEW_PRIOR_GAIN_TRAIN', dataset, step, float(loss.detach()),
                  float(consistency.detach()), float(prior_norm), float(gain_norm), flush=True)
            if source_forward is not None:
                print('DUALVIEW_ADDITIONAL_SOURCE_LOSS', dataset, step, float(source_loss.detach()), flush=True)
            if decision_objective is not None:
                print('DUALVIEW_SOURCE_DECISION_LOSS', dataset, step, float(decision_loss.detach()), flush=True)
            if feature_objective is not None:
                print('DUALVIEW_SOURCE_FEATURE_LOSS', dataset, step, float(feature_loss.detach()), flush=True)
        if check_source is not None:
            check_source(step)

    torch.cuda.synchronize()
    drawn_labels = torch.cat((label_a[pair_draws], label_b[pair_draws], label_a[single_draws]))
    drawn_margins = torch.cat((baseline_a[pair_draws], baseline_b[pair_draws], baseline_a[single_draws]))
    proof = proof_factory(dataset)
    proof.update(steps=steps, params=sum(p.numel() for p in model.parameters() if p.requires_grad),
                 restore_parameters=sum(p.numel() for p in model.parameters()),
                 gain_params=sum(p.numel() for p in model.gain.parameters()), seconds=monotonic()-started,
                 peak_cuda_bytes=torch.cuda.max_memory_allocated(),
                 native_complex_source_input=list(shape), native_complex_source_output=list(shape),
                 pseudo_labels_by_view=[int(accepted_a.sum()), int(accepted_b.sum())],
                 paired_eligible_by_pseudo_class=pair_sizes,
                 single_eligible_by_pseudo_class=[len(group) for group in single_groups],
                 impaired_draws_by_pseudo_class=torch.bincount(drawn_labels, minlength=classes).tolist(),
                 impaired_anchor_error_draws_by_pseudo_class=torch.bincount(
                     drawn_labels[drawn_margins<=0], minlength=classes).tolist(),
                 consistency_active_draws=int((pair_weights[pair_draws]>0).sum()),
                 paired_anchor_correct_disagreement_draws=int(
                     ((baseline_a[pair_draws]>0) != (baseline_b[pair_draws]>0)).sum()),
                 teacher_forward_samples=4*len(positions)+batch*steps+2+4*(feature_objective is not None),
                 **pair_stats)
    folder = Path(rt['run_root'])/'source'/dataset
    folder.mkdir(parents=True, exist_ok=False)
    with (folder/'source_positions.npy').open('xb') as handle:
        np.save(handle, positions, allow_pickle=False)
    torch.save(dict(proof=proof, weights=model.state_dict()), folder/'gain.pt')
    write(folder/'fit.json', proof)


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the preregistered dual-view source row and GPU')
    numerical_policy()
    if phase=='fit':
        fit(rt, dataset)
    else:
        inline.predict_on_panel(rt, dataset, PANEL, fixed_proof)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime, (RUN,), MODULE)


def publish(repo, output, context, ssh_config, gpu, wisig_gpu):
    learned.publish_pipeline(repo, output, context, ssh_config, gpu, RUN, MODULE, PANEL.exclude_wisig_runs,
                             wisig_gpu=wisig_gpu, fast_lora=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('dispatch').add_argument('runtime', type=Path)
    row = sub.add_parser('worker')
    row.add_argument('runtime', type=Path)
    row.add_argument('dataset', choices=tuple(base.ROWS))
    row.add_argument('phase', choices=('fit', 'predict'))
    launch = sub.add_parser('publish')
    for option in ('repo', 'output', 'context', 'ssh-config'):
        launch.add_argument('--'+option, type=Path, required=True)
    for option in ('gpu', 'wisig-gpu'):
        launch.add_argument('--'+option, type=int, required=True)
    args = vars(parser.parse_args())
    {'dispatch':dispatch, 'worker':worker, 'publish':publish}[args.pop('command')](**args)


if __name__=='__main__':
    main()
