"""PAWR-Net DURA follow-up that keeps channel physics while narrowing learned priors."""

import argparse
import copy
from pathlib import Path

import torch
from torch import nn

from . import packet_same_domain_dual as dual
from . import pawr_compression as trial
from . import pawr_compression_models as compact


RUN = '20261210-phase1-pawr-structured-distill-lora-wisig-s2026121171-r02'
MODES = ('prior4_gain32', 'prior3_gain32')
NAMES = ('native_baseline', 'pawr_net', 'gain32', *MODES)
PLAN = dict(zip(MODES, ((2, 2), (2, 1)), strict=True))
STEPS = 960


class PhysicalDura(compact.DuraStudent):
    def __init__(self, teacher, steps):
        nn.Module.__init__(self)
        from experiments.pamf_iq_joint_compact.models import transplant_core
        from experiments.pamf_reception_restore.models import Core
        from experiments.pamf_r17_fidelity.models import share_long_weights

        self.frozen = teacher.frozen
        self.steps = steps
        self.cg_per_window = sum(steps)
        src = copy.deepcopy(teacher.prior).cpu()
        self.prior = nn.ModuleList(Core(incoming=9, widths=(12, 16, 24, 28)) for _ in src)
        for initial, student in zip(src, self.prior, strict=True):
            transplant_core(initial, student)
        share_long_weights(self.prior)
        self.prior.to(next(teacher.parameters()).device)

    def forward(self, y):
        from experiments.pamf_action_restore.operators import real_dot
        from experiments.pamf_r46_cuda_graph import program as original
        from experiments.pamf_r65_inference.program import reused_map

        raw = dual.net.pair(y)
        coarse = self.frozen.coarse(raw)
        action, var = original.estimate(self.frozen.estimator, raw, coarse)
        current = dual.net.complex_iq(coarse)
        logvar = (var.log().clamp(-16, 4) / 8)[:, None, None].expand(-1, 1, y.shape[-1])
        for i, (n, prior) in enumerate(zip(self.steps, self.prior, strict=True)):
            error = y - action(current)
            adj = action.adjoint(error)
            whiten = dual.net.pair(adj)
            whiten = whiten / (whiten.square().mean((1, 2), keepdim=True) + 1e-6).sqrt()
            context = torch.cat((raw, coarse, dual.net.pair(current), whiten, logvar), 1)
            guess = dual.net.complex_iq(coarse + dual.net.SCALE * prior(context))
            if n == 2:
                current = reused_map(action, guess, current, var[:, None], adj)
            else:
                w = var[:, None].reciprocal()
                reg = dual.net.SCALE ** 2
                d = w * adj - (current - guess) / reg
                normal = action.adjoint(w * action(d)) + d / reg
                step = real_dot(d, d) / real_dot(d, normal).clamp_min(1e-20)
                current = current + step[:, None] * d
            if i == 0:
                first = current
        return first, current, error


def slim_gain(project, side, model):
    gain = compact.narrow_gain(model.gain, side).eval().requires_grad_(False)
    path = project/'runs'/RUN/side/'models'/'gain.pt'
    gain.load_state_dict(trial.weights(path, side, 'steps', trial.GAIN_STEPS)['state'], strict=True)
    return gain


def fit_prior(student, model, signal, cache, batch, mode, root):
    student.frozen.requires_grad_(False)
    student.prior.requires_grad_(True)
    params = list(student.prior.parameters())
    anchor = [p.detach().clone() for p in params]
    opt = torch.optim.AdamW(params, lr=.00012, weight_decay=.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.000012)
    for step in range(1, STEPS + 1):
        y, x, clean, wanted = trial.sample(signal, cache, batch, ('dura_mid','dura','error'))
        out = trial.student_dura(student, model, y)
        loss = compact.branch_loss('dura', out, wanted, y, x, clean)
        loss = loss + 2. * dual.group_deviation(params, anchor)
        grad = dual.step_update(loss, opt, params)
        opt.step()
        sched.step()
        if step == 1 or step % 160 == 0:
            print('PAWR_PHYS_PRIOR', model.side, mode, step, float(loss.detach()), float(grad), flush=True)
    student.requires_grad_(False)
    trial.save(root/f'{mode}-prior.pt', dict(side=model.side, mode=mode, steps=STEPS,
                                          state=student.prior.state_dict()))


def fit(project, side, out, batch):
    torch.manual_seed(trial.SEED + 12)
    model, amp, dose, cutoff = trial.teacher(project, side)
    gain = slim_gain(project, side, model)
    students = {mode: PhysicalDura(model.dura, PLAN[mode]).eval() for mode in MODES}
    probe = torch.randn(2, 256 if side == 'wisig' else 8192, dtype=torch.complex64, device='cuda:0')
    with torch.no_grad():
        for mode, dura in students.items():
            if compact.parameter_count(dura) >= compact.parameter_count(model.dura):
                raise ValueError('Structured DURA pruning must remove unique parameters')
            branch = compact.Branches(side, gain, dura)
            if not bool(trial.forward(branch, amp, dose, cutoff, probe).isfinite().all()):
                raise ValueError('Physical DURA real-checkpoint smoke failed')
    print('PAWR_PHYS_SMOKE', side, flush=True)
    bank, rows, cal = trial.source(project, side)
    cache = trial.source_cache(model, amp, dose, cutoff, bank, rows, batch)
    signal = trial.training_signals(bank, rows)
    for mode, dura in students.items():
        fit_prior(dura, model, signal, cache, batch, mode, out/'models')
        branch = compact.Branches(side, gain, dura)
        trial.optimize_heads(branch, amp, dose, cutoff, bank, cal, signal, cache, batch, mode, out/'models')


def select_heads(path, side, mode, amp, dose, cutoff):
    state = trial.weights(path, side, 'mode', mode)
    if state['steps'] != trial.HEAD_STEPS:
        raise ValueError('Wrong frozen selection training budget')
    a, d = copy.deepcopy(amp), copy.deepcopy(dose)
    a.load_state_dict(state['amplitude'], strict=True)
    d.load_state_dict(state['dose'], strict=True)
    t = torch.tensor(state['threshold'], device='cuda:0')
    if t.shape != cutoff.shape or not bool(t.isfinite().all()):
        raise ValueError('Wrong physical DURA dose threshold')
    return a, d, t


def load_all(project, side, root):
    model, amp, dose, cutoff = trial.teacher(project, side)
    gain = slim_gain(project, side, model)
    old = project/'runs'/RUN/side/'models'/'gain32.pt'
    yield 'pawr_net', model, amp, dose, cutoff
    yield 'gain32', compact.Branches(side, gain, model.dura), *select_heads(old, side, 'gain32', amp, dose, cutoff)
    for mode in MODES:
        dura = PhysicalDura(model.dura, PLAN[mode]).eval().requires_grad_(False)
        saved = trial.weights(root/f'{mode}-prior.pt', side, 'mode', mode)
        if saved['steps'] != STEPS:
            raise ValueError('Wrong fixed prior budget')
        dura.prior.load_state_dict(saved['state'], strict=True)
        branch = compact.Branches(side, gain, dura)
        yield mode, branch, *select_heads(root/f'{mode}.pt', side, mode, amp, dose, cutoff)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=('fit','predict','timing','score'))
    p.add_argument('side', choices=('wisig','lora'))
    p.add_argument('project', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--batch', type=int, default=32)
    a = p.parse_args()
    if a.stage == 'fit':
        fit(a.project, a.side, a.out, a.batch)
    elif a.stage == 'predict':
        trial.predict(a.project, a.side, a.out, a.batch, loader=load_all, names=NAMES)
    elif a.stage == 'timing':
        trial.timing(a.project, a.side, a.out, loader=load_all)
    else:
        trial.score(a.project, a.side, a.out, names=NAMES)


if __name__ == '__main__':
    main()
