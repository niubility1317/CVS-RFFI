"""Refine the nominal channel action using cues from both native recovery branches."""

import argparse
import copy
import math
import os
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main import unified_corrective_map as wave
from experiments.pamf_lora_main import unified_observation_precision as previous
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_first_prior_realgain import transport
from experiments.pamf_reception_restore.models import Core
from experiments.pamf_restoration.models import pair


RUN = f'20261201-phase1-unified-action-refinement-s{wave.SEED}-r01'
MODULE = 'experiments.pamf_lora_main.unified_action_refinement'
PANEL = base.ScreenPanel(RUN, 'unified_action_refinement', 2026120381, 'rtl_4', 200,
    exclude_wisig_runs=(*previous.PANEL.exclude_wisig_runs, previous.RUN), wisig_rx='8-8',
    wisig_blind=5200, wisig_split='cross_both',
    comparisons=('original_raw_protection', 'frozen_action_map'))
DELAYS = (1, 2, 4, 8, 16, 24, 32, 48)
KERNEL_CAP, MAIN_CAP, IMAGE_CAP = .10, .15, .10
SOURCE_WEIGHT, PRIOR_LR = .20, 2e-5


class ActionResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.field = Core(incoming=13, outgoing=4, widths=(16, 24, 32, 48))
        self.taps = nn.Linear(48, 2*len(DELAYS))
        nn.init.zeros_(self.field.out.weight)
        nn.init.zeros_(self.field.out.bias)
        nn.init.zeros_(self.taps.weight)
        nn.init.zeros_(self.taps.bias)
        self.register_buffer('delays', torch.tensor(DELAYS, dtype=torch.long))

    def forward(self, observed, coarse, posterior, local_reference, variance, nominal):
        local_error = observed-nominal(local_reference)
        posterior_error = observed-nominal(posterior)
        logvar = variance.log().clamp(-16, 4)[:, None, None].expand(-1, 1, observed.shape[-1])/8
        signals = (observed, coarse, posterior, local_reference, posterior_error, local_error)
        features = self.field.encoder(torch.cat((*map(pair, signals), logvar), dim=1))
        value = features[-1]
        re, im = self.taps(value.mean(-1)).tanh().chunk(2, dim=-1)
        echo = (KERNEL_CAP/math.sqrt(2*len(DELAYS)))*torch.complex(re, im)
        kernel = nominal.kernel.scatter_add(1, self.delays.expand(len(echo), -1), echo)
        for decoder, skip in zip(self.field.decode, features[-2::-1], strict=True):
            up = F.interpolate(value, size=skip.shape[-1], mode='linear', align_corners=False)
            value = decoder(torch.cat((up, skip), dim=1))
        main_re, main_im, image_re, image_im = self.field.out(value).tanh().unbind(1)
        main = nominal.main + MAIN_CAP/math.sqrt(2)*torch.complex(main_re, main_im)
        image = nominal.image + IMAGE_CAP/math.sqrt(2)*torch.complex(image_re, image_im)
        return Action(kernel, main, image)


def source_observation_loss(action, observed, clean, scale):
    power = packet_scale(observed).square().flatten()
    error = (observed-action(clean/scale)).abs().square().mean(-1)/power
    return SOURCE_WEIGHT*error.log1p().mean()


class ActionRefinementUpdate(nn.Module):
    def __init__(self, reference_prior):
        super().__init__()
        self.prior = copy.deepcopy(reference_prior).requires_grad_(True)
        self.gain = ActionResidual()

    def forward(self, frozen_tail, anchor, observed, scale, coarse, original, phase, local_reference,
                _bands, variance, action, *, include_diagnostic=False, source_clean=None):
        refined = self.gain(observed, coarse, original, local_reference, variance, action)

        def finish(channel):
            current = coarse
            for prior in (self.prior, *frozen_tail):
                current = wave.r17.stage(prior, observed, coarse, current, variance, channel)
            return transport(anchor, phase*(current-original), scale)

        final = finish(refined)
        if source_clean is not None:
            return final, source_observation_loss(refined, observed, source_clean, scale)
        if include_diagnostic:
            return finish(action), final
        return final


def fixed_proof(dataset):
    return dict(wave.fixed_proof(dataset), run_id=RUN, target_panel_seed=PANEL.seed,
                architecture='UnifiedCorrectiveMAP with ActionRefinementUpdate',
                initialization='official dual branches with copied first R17 prior and zero action residual',
                action_delay_positions=list(DELAYS), action_caps=[KERNEL_CAP, MAIN_CAP, IMAGE_CAP],
                calibrated_action_stages=3, fixed_original_variance=True,
                source_observation_weight=SOURCE_WEIGHT, first_prior_lr=PRIOR_LR,
                source_observation='paired clean IQ under predicted action; no exact simulator field')


def bind(rt, dataset):
    return wave.bind(rt, dataset, update_factory=ActionRefinementUpdate)


def source_forward(model, clean, *encoded):
    return model.update(model.inherited.physical.priors[1:], *encoded, source_clean=clean)


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the preregistered action-refinement worker')
    numerical_policy()
    if phase=='fit':
        wave.dualview.fit(rt, dataset, binder=bind, encoder=wave.encode, proof_factory=fixed_proof,
                          pair_policy=wave.correctable.pair_policy, source_forward=source_forward,
                          prior_lr=PRIOR_LR)
    else:
        wave.predict(rt, dataset, panel=PANEL, binder=bind, proof_factory=fixed_proof)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime, (RUN,), MODULE)


def publish(repo, output, context, ssh_config, gpu, wisig_gpu):
    parents = (wave.PARENT, wave.ANCHOR, *PANEL.exclude_wisig_runs)
    learned.publish_pipeline(repo, output, context, ssh_config, gpu, RUN, MODULE, parents,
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
