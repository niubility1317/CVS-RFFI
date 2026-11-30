"""Source-teacher training of a common real-gain and last R17 prior fusion."""
import argparse
import copy
import math
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main.dura_real_gain_fit import (DEVICE, LORA_ACTION, LORA_GAIN,
    WISIG_CACHE, WISIG_PACKET, WISIG_PARENT, as_complex)
from experiments.pamf_lora_main.shared_dura_realgain import SharedBoundedGain
from experiments.pamf_lora_main.shared_dura_realgain_run import REFERENCE, dispatch, score
from experiments.pamf_lora_main import shared_twoprior_run as shared
from experiments.pamf_lora_main.shared_practical_urban_run import practical_pool, source_teacher, teacher_kl
from experiments.pamf_lora_main.shared_phasetrack_run import SharedPhaseTrackGain
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map

RUN = '20261128-phase1-shared-fullfusion-gain-s2026112957-r01'
PARENT = '20261128-phase1-dura-realgain-crossdata-s2026112845-r02'
SEED, STEPS = 2026112957, 1000
BATCH = {'lora': 2, 'wisig': 16}
ANCHOR_REAL = {'lora': True, 'wisig': False}


class SharedFullSpectrumGain(SharedBoundedGain):
    """Real gains at each frequency of the complete native packet."""
    def __init__(self, width, *, anchor_real, correction_cap=.05):
        super().__init__(width, anchor_real=anchor_real, correction_cap=correction_cap)
        self.register_buffer('full_edit_band', torch.fft.fftfreq(8*width).abs() > 0, persistent=False)

    def forward(self, received, real_gain, r17, action):
        if (received.ndim != 2 or received.shape != real_gain.shape or received.shape != r17.shape or
                received.shape[-1] != 8*self.width or not received.is_complex()):
            raise ValueError('Expected matching complex native packets')
        anchor = torch.where(self.anchor_real, real_gain, r17)
        other = torch.where(self.anchor_real, r17, real_gain)
        back = action.adjoint(received-action(anchor))
        y, a, b, residual = (torch.fft.fft(z, norm='ortho') for z in (received, real_gain, r17, back))
        scale = y.abs().square().mean(-1, keepdim=True).clamp_min(1e-6)
        local = tuple(z.abs().square()/scale for z in (y, a, b, residual))
        shared_features = tuple(z.mean(-1, keepdim=True).expand_as(z) for z in local)
        features = torch.stack((*local, *shared_features), dim=1).log1p()
        gains = self.net(features).tanh()
        difference = torch.fft.fft(other-anchor, norm='ortho')
        correction = self.full_edit_band*(gains[:, 0]*difference + .25*gains[:, 1]*residual)
        delta = torch.fft.ifft(correction, norm='ortho')
        delta_rms = delta.abs().square().mean(-1, keepdim=True).clamp_min(1e-20).sqrt()
        anchor_rms = anchor.abs().square().mean(-1, keepdim=True).sqrt()
        return anchor + (self.correction_cap*anchor_rms/delta_rms).clamp(max=1.)*delta


class ActionWithVariance:
    def __init__(self, action, variance):
        self.action, self.variance = action, variance

    def __call__(self, value):
        return self.action(value)

    def adjoint(self, value):
        return self.action.adjoint(value)


class SharedPhysicalSolveGain(SharedPhaseTrackGain):
    """Apply the same physical solver to the fused and frozen-anchor priors."""
    def forward(self, received, real_gain, r17, action):
        mixed = super().forward(received, real_gain, r17, action)
        anchor = torch.where(self.anchor_real, real_gain, r17)
        mixed_map = weighted_map(action, received, mixed, action.variance, steps=2, initial=mixed)
        anchor_map = weighted_map(action, received, anchor, action.variance, steps=2, initial=anchor)
        delta = mixed_map-anchor_map
        delta_rms = delta.abs().square().mean(-1, keepdim=True).clamp_min(1e-20).sqrt()
        anchor_rms = anchor.abs().square().mean(-1, keepdim=True).sqrt()
        return anchor + (self.correction_cap*anchor_rms/delta_rms).clamp(max=1.)*delta


def load_trainable_r17(project, dataset, *, train_all_priors=False, prior_cap=.01, train_action=False):
    if dataset == 'lora':
        from experiments.pamf_lora_main import w24_joint_pamf as joint
        from experiments.pamf_lora_main import w24_native_training as native
        old = read(project / 'runs' / LORA_GAIN / 'frequency_inphase_native' / 'fit-inputs.json')
        contract = joint.source_contract(Path(old['source_root']))
        model = native.dura_model(project / 'runs' / LORA_ACTION, contract, DEVICE).eval()
        prior = model.priors[-1]

        def forward(y):
            with torch.set_grad_enabled(train_action and torch.is_grad_enabled()):
                _, action, variance = model.estimate(pair(y))
            return model(y), ActionWithVariance(action, variance)
    else:
        from experiments.pamf_unrolled_restore.runtime import load_checkpoint
        path = project / 'runs' / WISIG_PARENT / 'unroll_unshared' / 'native_map_prior' / 'final.pt'
        model, proof = load_checkpoint(path, DEVICE)
        if (proof['candidate'], proof['epoch'], proof['updates']) != ('unroll_unshared', 20, 4940):
            raise ValueError('Expected original same-contract R17 source checkpoint')
        prior = model.prior[-1]

        def forward(y):
            if train_action:
                from experiments.pamf_lora_main.shared_action_training import differentiable_wisig_outputs
                p, variance, action, _ = differentiable_wisig_outputs(model, pair(y))
            else:
                p, variance, action, _ = model.training_outputs(pair(y))
            return complex_iq(p), ActionWithVariance(action, variance)
    original = copy.deepcopy(model).eval().requires_grad_(False)
    model.requires_grad_(False)
    prior_modules = model.priors if dataset == 'lora' else model.prior
    (prior_modules if train_all_priors else prior).requires_grad_(True)
    if train_action:
        (model.estimator if dataset == 'lora' else model.frozen.estimator).requires_grad_(True)
    raw_forward = forward

    def forward(y):
        physical, action = raw_forward(y)
        with torch.no_grad():
            reference = original(y) if dataset == 'lora' else complex_iq(original.training_outputs(pair(y))[0])
        return bound_prior(reference, physical, cap=prior_cap), action

    return model, prior, forward


def bound_prior(reference, physical, *, cap=.01):
    if not math.isfinite(cap) or cap <= 0:
        raise ValueError('Positive finite prior correction cap required')
    delta = physical-reference
    rms = delta.abs().square().mean(-1, keepdim=True).clamp_min(1e-20).sqrt()
    limit = cap*reference.abs().square().mean(-1, keepdim=True).sqrt()
    return reference + (limit/rms).clamp(max=1.)*delta


def restore(received, r17, gain, model, *, gain_input_scale=None, train_real=False, return_action=False):
    scale = received.abs().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    y = received / scale
    with torch.set_grad_enabled(train_real and torch.is_grad_enabled()):
        if gain_input_scale is None:
            real = gain(y)
        else:
            original_scale = scale * gain_input_scale
            real = gain(y * original_scale) / original_scale
    physical, action = r17(y)
    result = (model(y, real, physical, action) * scale, physical * scale, real * scale)
    return (*result, action) if return_action else result


def paired_action_consistency(action, clean, observed):
    """Source-only observation consistency in the action estimator's input scale."""
    if clean.shape != observed.shape or not clean.is_complex() or not observed.is_complex():
        raise ValueError('Matching complex source clean/observed packets required')
    scale = observed.abs().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
    return (action(clean / scale) - observed / scale).abs().square().mean()


def joint_failure_signals(clean, observed, output, input_scale, frozen_r17, frozen_gain, native_gain):
    """Produce source teacher views on the original-amplitude target expert paths."""
    clean_native, observed_native = clean * input_scale, observed * input_scale
    with torch.no_grad():
        physical, _ = frozen_r17(observed_native)
        real = frozen_gain(observed_native) if native_gain else frozen_gain(observed) * input_scale
    return clean_native, physical, real, output * input_scale


def source_anchor_margin(clean_logits, anchor_logits, output_logits, *, confidence=.95, margin=.1):
    """Keep/improve the clean teacher's pseudo-class margin relative to the frozen expert."""
    if clean_logits.ndim != 2 or clean_logits.shape != anchor_logits.shape or clean_logits.shape != output_logits.shape:
        raise ValueError('Matching source teacher logits required')
    if not all(torch.isfinite(z).all() for z in (clean_logits, anchor_logits, output_logits)):
        raise ValueError('Finite source teacher logits required')
    with torch.no_grad():
        probabilities = clean_logits.softmax(-1)
        accepted = probabilities.max(-1).values >= confidence
        labels = probabilities.argmax(-1)
        mask = torch.nn.functional.one_hot(labels, clean_logits.shape[-1]).bool()
        anchor_margin = anchor_logits.gather(1, labels[:, None]).squeeze(1) - anchor_logits.masked_fill(mask, -torch.inf).max(-1).values
    output_margin = output_logits.gather(1, labels[:, None]).squeeze(1) - output_logits.masked_fill(mask, -torch.inf).max(-1).values
    penalty = torch.relu(anchor_margin + margin - output_margin)
    return (penalty * accepted).sum() / accepted.sum().clamp_min(1)


def make_eval_gain(dataset, r17):
    class EvalGain(SharedPhysicalSolveGain):
        def forward(self, received, real_gain, physical, action):
            physical, action = r17(received)
            return super().forward(received, real_gain, physical, action)
    return lambda width: EvalGain(width, anchor_real=ANCHOR_REAL[dataset], correction_cap=.05)


def fit(rt, dataset, *, initial_anchor_identity=True,
        solver_description='two_cg_steps_fused_minus_anchor', final_correction_capped=True,
        extra_gradient_layer=None, native_lora_gain=False, pseudo_ce_weight=0.,
        train_all_priors=False, prior_cap=.01, pseudo_wrong_weight=1., train_action=False,
        clean_teacher_weight=0., train_real=False, action_pair_weight=0., second_source_view=False,
        anchor_margin_weight=0., joint_failure_weight=0., seed=None, source_pool=None,
        fusion_type=None, proof_details=None):
    source, ids, frozen_r17, gain = shared.experts(rt, dataset)
    frozen_gain = shared.experts(rt, dataset)[3] if train_real else None
    teacher = source_teacher(rt, dataset)
    seed = SEED if seed is None else seed
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    view_rng = torch.Generator(device=DEVICE).manual_seed(seed + 71) if second_source_view else None
    r17_model, last, r17 = load_trainable_r17(Path(rt['project']), dataset,
                                               train_all_priors=train_all_priors, prior_cap=prior_cap,
                                               train_action=train_action)
    fusion = SharedPhysicalSolveGain if fusion_type is None else fusion_type
    model = fusion(shared.WIDTH[dataset], anchor_real=ANCHOR_REAL[dataset], correction_cap=.05).to(DEVICE).train()
    trainable_prior = [p for p in r17_model.parameters() if p.requires_grad]
    params = list(model.parameters()) + trainable_prior
    groups = [{'params': model.parameters(), 'lr': 3e-4}, {'params': trainable_prior, 'lr': 1e-5}]
    if train_real:
        gain.spectral_module.requires_grad_(True)
        real_params = list(gain.spectral_module.parameters())
        params += real_params
        groups.append({'params': real_params, 'lr': 1e-5})
    opt = torch.optim.AdamW(groups, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: .1+.9*(1+math.cos(math.pi*step/STEPS))/2)
    started = monotonic()
    pseudo_counts = torch.zeros(3, dtype=torch.int64, device=DEVICE)
    joint_failure_count = torch.zeros(2, dtype=torch.int64, device=DEVICE)

    def objective(clean, observed, check=False):
        input_scale = observed.abs().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        clean, observed = clean/input_scale, observed/input_scale
        gain_scale = input_scale if native_lora_gain and dataset == 'lora' else None
        output, physical, real, action = restore(observed, r17, gain, model, gain_input_scale=gain_scale,
                                                  train_real=train_real, return_action=True)
        preserved, physical_clean, real_clean = restore(clean, r17, gain, model, gain_input_scale=gain_scale, train_real=train_real)
        clean_scale = clean.abs().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        with torch.no_grad():
            reference, _ = frozen_r17(clean/clean_scale)
            reference = reference*clean_scale
            clean_logits = teacher(clean)
        if ANCHOR_REAL[dataset] and train_real:
            with torch.no_grad():
                fixed_anchor = frozen_gain(clean * gain_scale) / gain_scale if gain_scale is not None else frozen_gain(clean / clean_scale) * clean_scale
        else:
            fixed_anchor = real_clean if ANCHOR_REAL[dataset] else reference
        wave = ((output-clean)/clean_scale).abs().square().mean()
        keep = ((preserved-fixed_anchor)/clean_scale).abs().square().mean()
        prior_keep = ((physical_clean-reference)/clean_scale).abs().square().mean()
        output_logits = teacher(output)
        loss = (teacher_kl(clean_logits, output_logits) + .2*teacher_kl(clean_logits, teacher(physical))
                + .2*wave + 1.5*keep + .5*prior_keep)
        if clean_teacher_weight:
            loss = loss + clean_teacher_weight * teacher_kl(clean_logits, teacher(preserved))
        if train_real:
            loss = loss + .2 * teacher_kl(clean_logits, teacher(real))
        if action_pair_weight:
            loss = loss + action_pair_weight * paired_action_consistency(action, clean, observed)
        if anchor_margin_weight:
            with torch.no_grad():
                if ANCHOR_REAL[dataset]:
                    if frozen_gain is None:
                        raise ValueError('Frozen real-gain expert required for margin reference')
                    anchor = frozen_gain(observed * gain_scale) / gain_scale if gain_scale is not None else frozen_gain(observed)
                else:
                    anchor, _ = frozen_r17(observed)
                anchor_logits = teacher(anchor)
            loss = loss + anchor_margin_weight * source_anchor_margin(clean_logits, anchor_logits, output_logits)
        if joint_failure_weight:
            if frozen_gain is None:
                raise ValueError('Joint-failure training requires the original frozen real-gain expert')
            from experiments.pamf_lora_main.shared_source_pseudolabel import joint_expert_failure_ce
            clean_native, original_r17, original_real, output_native = joint_failure_signals(
                clean, observed, output, input_scale, frozen_r17, frozen_gain, gain_scale is not None)
            with torch.no_grad():
                hard_clean_logits = teacher(clean_native)
                r17_logits, real_logits = teacher(original_r17), teacher(original_real)
            hard_loss, hard = joint_expert_failure_ce(hard_clean_logits, r17_logits, real_logits, teacher(output_native))
            loss = loss + joint_failure_weight * hard_loss
            with torch.no_grad():
                joint_failure_count[0] += hard.sum()
                joint_failure_count[1] += hard.numel()
        if pseudo_ce_weight:
            from experiments.pamf_lora_main.shared_source_pseudolabel import source_pseudo_ce
            pseudo_loss, accepted = source_pseudo_ce(clean_logits, output_logits, wrong_weight=pseudo_wrong_weight)
            loss = loss + pseudo_ce_weight*pseudo_loss
            with torch.no_grad():
                pseudo_counts[0] += accepted.sum()
                pseudo_counts[1] += accepted.numel()
                pseudo_counts[2] += (accepted & (output_logits.argmax(-1) != clean_logits.argmax(-1))).sum()
        if check:
            anchor = real if ANCHOR_REAL[dataset] else physical
            if initial_anchor_identity:
                torch.testing.assert_close(output, anchor, rtol=0, atol=0)
            targets = (model.net[-1].weight, model.phase_net[-1].weight, last.out.weight)
            if train_all_priors:
                modules = r17_model.priors if dataset == 'lora' else r17_model.prior
                targets += (modules[0].out.weight,)
            if train_action:
                estimator = r17_model.estimator if dataset == 'lora' else r17_model.frozen.estimator
                targets += (estimator.global_head.weight,)
            if train_real:
                final_layer = gain.spectral_module.gain[-1] if dataset == 'lora' else gain.spectral_module.net[-1]
                targets += (final_layer.weight,)
            if extra_gradient_layer is not None:
                targets += (getattr(model, extra_gradient_layer)[-1].weight,)
            grads = torch.autograd.grad(loss, targets, retain_graph=True)
            if any(not torch.isfinite(g).all() or not bool(g.norm() > 0) for g in grads):
                raise ValueError('Both gain and last prior need finite nonzero gradients')
        return loss

    def batch_objective(clean, observed, check=False):
        first = objective(clean, observed, check=check)
        if not second_source_view:
            return first
        from experiments.pamf_lora_main.w24_native_dura import source_pair
        another_clean, another_observed, _, _ = source_pair(clean, view_rng)
        return .5 * (first + objective(another_clean, another_observed))

    def smoke(clean, observed):
        n = min(BATCH[dataset], len(clean))
        batch_objective(as_complex(clean[:n]), as_complex(observed[:n]), check=True)
        print('SHARED_FULLFUSION_REAL_CHECKPOINT_SMOKE', dataset, n, 'PASS', flush=True)

    make_pool = practical_pool if source_pool is None else source_pool
    clean_pool, observed_pool, counts = make_pool(source, ids, dataset, smoke)
    for step in range(1, STEPS+1):
        chosen = rng.choice(len(clean_pool), BATCH[dataset], replace=False)
        loss = batch_objective(as_complex(clean_pool[chosen]), as_complex(observed_pool[chosen]), check=step == 1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite source-only objective')
        opt.step()
        schedule.step()
        if step == 1 or step % 50 == 0:
            print('SHARED_FULLFUSION_FIT', dataset, step, float(loss.detach()), float(norm), flush=True)
    torch.cuda.synchronize()
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, seed=seed, updates=STEPS,
        batch=BATCH[dataset], U_pool=len(ids), simulation_pool=len(clean_pool), simulation_scenes=counts,
        simulation_seed=seed+61, U_exposures=STEPS*BATCH[dataset],
        F_reads=(1+int(second_source_view))*(3+int(bool(clean_teacher_weight))+int(train_real)+int(bool(anchor_margin_weight))+4*int(bool(joint_failure_weight)))*(STEPS+1)*BATCH[dataset], TX_reads=0, V_reads=0, target_reads=0,
        teacher='LoRa W24 E104' if dataset == 'lora' else 'WiSig Tri-SIG-TIME SSL F0 default head',
        lora_backward='exact scipy forward; WideTracker surrogate gradient' if dataset == 'lora' else 'not applicable',
        anchor='real_gain' if ANCHOR_REAL[dataset] else 'r17',
        correction_rms_fraction_cap=.05 if final_correction_capped else None,
        anchor_selection='previously exposed source V low-urban strongest of real-gain and R17',
        prior_parent=LORA_ACTION if dataset == 'lora' else WISIG_PARENT, prior_rms_fraction_cap=prior_cap, spectrum='full_native_packet_fft', projected_solver=solver_description, phase_tracking='bounded_packet_local_relative_adjacent_iq',
        gain_parameters=sum(p.numel() for p in model.parameters()),
        last_prior_parameters=sum(p.numel() for p in last.parameters()),
        total_r17_parameters=sum(p.numel() for p in r17_model.parameters()),
        seconds=monotonic()-started, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    if not final_correction_capped:
        proof['pre_solve_prior_rms_fraction_cap'] = .05
    if native_lora_gain:
        proof['lora_gain_input'] = 'original_packet_amplitude' if dataset == 'lora' else 'normalized_default'
    if pseudo_ce_weight:
        accepted, exposed, wrong = pseudo_counts.cpu().tolist()
        proof['source_pseudo_labels'] = dict(teacher='clean source-U default head', threshold=.95,
            weight=pseudo_ce_weight, wrong_weight=pseudo_wrong_weight, accepted=accepted, exposures=exposed,
            accepted_current_output_wrong=wrong, includes_one_smoke_batch=True)
    if train_all_priors:
        proof['trainable_r17_priors'] = len(r17_model.priors if dataset == 'lora' else r17_model.prior)
        proof['trainable_r17_prior_parameters'] = sum(p.numel() for p in (r17_model.priors if dataset == 'lora' else r17_model.prior).parameters())
    if train_action:
        estimator = r17_model.estimator if dataset == 'lora' else r17_model.frozen.estimator
        proof['trainable_action_parameters'] = sum(p.numel() for p in estimator.parameters())
    if clean_teacher_weight:
        proof['clean_teacher_kl_weight'] = clean_teacher_weight
    if train_real:
        proof['trainable_real_gain_parameters'] = sum(p.numel() for p in gain.spectral_module.parameters())
        proof['real_gain_teacher_kl_weight'] = .2
    if action_pair_weight:
        proof['source_paired_action_consistency_weight'] = action_pair_weight
    if second_source_view:
        proof['source_views_per_sample'] = 2
        proof['source_view_exposures'] = 2*STEPS*BATCH[dataset]
        proof['second_source_view_seed'] = SEED + 71
    if anchor_margin_weight:
        proof['source_frozen_anchor_margin'] = dict(weight=anchor_margin_weight, margin=.1, confidence=.95)
    if joint_failure_weight:
        hard_count, exposed = joint_failure_count.cpu().tolist()
        proof['source_joint_expert_failure'] = dict(weight=joint_failure_weight, confidence=.95,
            selected=hard_count, exposures=exposed, includes_one_smoke_batch=True,
            condition='both original R17 and original real-gain teacher predictions differ from clean pseudo-label')
    if proof_details is not None:
        proof.update(proof_details)
    folder = Path(rt['run_root']) / dataset
    with (folder / 'gain.pt').open('xb') as stream:
        torch.save(dict(weights=model.state_dict(), proof=proof), stream)
    with (folder / 'prior_last.pt').open('xb') as stream:
        torch.save(last.state_dict(), stream)
    if train_all_priors:
        with (folder / 'prior_all.pt').open('xb') as stream:
            modules = r17_model.priors if dataset == 'lora' else r17_model.prior
            torch.save(modules.state_dict(), stream)
    if train_action:
        with (folder / 'action.pt').open('xb') as stream:
            torch.save(estimator.state_dict(), stream)
    if train_real:
        with (folder / 'real_expert.pt').open('xb') as stream:
            torch.save(gain.spectral_module.state_dict(), stream)
    write(folder / 'fit.json', proof)


def predict(rt, dataset):
    source, ids, _, gain = shared.experts(rt, dataset)
    r17_model, last, r17 = load_trainable_r17(Path(rt['project']), dataset)
    last.load_state_dict(torch.load(Path(rt['run_root']) / dataset / 'prior_last.pt', map_location=DEVICE, weights_only=True), strict=True)
    r17_model.eval().requires_grad_(False)
    old_experts, old_gain = shared.experts, shared.SharedTwoPriorGain
    shared.experts = lambda _rt, _dataset: (source, ids, r17, gain)
    shared.SharedTwoPriorGain = make_eval_gain(dataset, r17)
    shared.SEED, shared.STEPS = SEED, STEPS
    try:
        shared.predict(rt, dataset, allow_source_f_guidance=True)
    finally:
        shared.experts, shared.SharedTwoPriorGain = old_experts, old_gain


def worker(runtime, dataset):
    rt = read(runtime)
    fit(rt, dataset)
    predict(rt, dataset)
    result = subprocess.run([sys.executable, '-u', '-m', __spec__.name, 'score', str(runtime), dataset],
                            env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL, check=False)
    if result.returncode:
        raise RuntimeError('Independent source scoring failed')


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {k: source[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
        release_root=str(releases / f'{RUN}-release'), run_root=str(runs / RUN),
        lora_frozen_root=str(runs / PARENT), allowed_gpus=[2, 3],
        external_releases=[str(runs / n) for n in (LORA_ACTION, LORA_GAIN, WISIG_CACHE,
            WISIG_PACKET, WISIG_PARENT, PARENT, '20261128-diagnostic-lora-r69-full-w24-s2026112895-r01')]
            + [str(releases / REFERENCE)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for phase in ('dispatch', 'worker', 'score'):
        child = commands.add_parser(phase)
        child.add_argument('runtime', type=Path)
        if phase != 'dispatch':
            child.add_argument('dataset', choices=('lora', 'wisig'))
    pub = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'dispatch':
        dispatch(args['runtime'], worker_module=__spec__.name)
    elif action == 'score':
        score(read(args['runtime']), args['dataset'])
    elif action == 'worker':
        worker(**args)
    else:
        publish(**args)
