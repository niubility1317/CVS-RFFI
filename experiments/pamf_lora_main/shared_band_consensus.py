"""Accept a frozen recovery only when disjoint spectral edits support it."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path, PurePosixPath

import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_retrain_pair as trained
from experiments.pamf_lora_main import shared_scratch_train as source
from experiments.pamf_lora_main import shared_trajectory_pilot_predict as pilot
from experiments.pamf_lora_main import shared_trajectory_pilot_score as scoring
from experiments.pamf_lora_main.dura_real_gain_fit import LORA_GAIN, WISIG_CACHE, WISIG_PARENT, lora_models, wisig_models
from experiments.pamf_lora_main.shared_protected_anchor_pilot import final_screen


RUN = '20261130-phase1-shared-band-consensus-pilot-s2026113019-r01'
MODULE = 'experiments.pamf_lora_main.shared_band_consensus'
FUSION = trained.run_id('innovation', 'train')
WIDTH = {8192: 1024, 256: 256}
BANDS = 8
EXITS = ('anchor', 'proposal', 'even_bands', 'odd_bands', 'final')


def probe_waveforms(anchor, proposal):
    if anchor.shape != proposal.shape or anchor.ndim != 2 or not anchor.is_complex() or not proposal.is_complex():
        raise ValueError('Expected paired complex native packets')
    width = WIDTH[anchor.shape[-1]]
    residual = (proposal-anchor).unflatten(-1, (-1, width))
    delta = torch.fft.fft(residual, norm='ortho')
    bands = torch.arange(width, device=delta.device) // (width // BANDS)
    even = torch.fft.ifft(delta * bands.remainder(2).eq(0), norm='ortho').flatten(-2)
    odd = torch.fft.ifft(delta * bands.remainder(2).eq(1), norm='ortho').flatten(-2)
    return anchor + even, anchor + odd


def select_waveform(anchor, proposal, probe_a, probe_b, recognize):
    logits = torch.stack([recognize(y) for y in (anchor, proposal, probe_a, probe_b)])
    if logits.ndim != 3 or logits.shape[1] != len(anchor) or not torch.isfinite(logits).all():
        raise ValueError('Expected finite frozen default-head logits for each hypothesis')
    a, p, left, right = logits.argmax(-1)
    accepted = (p != a) & (left == p) & (right == p)
    return torch.where(accepted[:, None], proposal, anchor)


def load_restorer(rt, project, dataset, recognize):
    if read(project/'runs'/FUSION/'state.json').get('status') != 'SOURCE_FROZEN':
        raise ValueError('The fixed legal fusion weights must already be frozen')
    with trained.formal_scope('innovation'):
        fusion = trained.formal.load_candidate(project, dataset)
    if dataset == 'lora':
        _, _, anchor = lora_models(project, waveform_only=True)
    elif dataset == 'wisig':
        _, _, physical = wisig_models(project, rt['frozen_sources'])
        anchor = lambda received: physical(received)[0]
    else:
        raise ValueError('Expected a registered packet dataset')

    @torch.no_grad()
    def restore(received, *, return_trajectory=False):
        protected = anchor(received)
        proposal = fusion(received)
        even, odd = probe_waveforms(protected, proposal)
        final = select_waveform(protected, proposal, even, odd, recognize)
        if return_trajectory:
            return dict(raw=received, anchor=protected, proposal=proposal,
                        even_bands=even, odd_bands=odd, final=final)
        return final

    return restore


@contextmanager
def pilot_scope(rt=None):
    load_reader = pilot.source_teacher
    summarize = scoring.summarize
    readers = {}

    def registered_reader(runtime, dataset):
        reader = load_reader(runtime, dataset)
        readers[dataset] = reader
        return reader

    settings = dict(RUN=RUN, MODULE=MODULE, CANDIDATE_RUNS=dict.fromkeys(pilot.ROWS, FUSION),
                    CANDIDATE_SEED=trained.SEED, EXIT_MODES=EXITS, source_teacher=registered_reader,
                    load_candidate=lambda project, dataset: load_restorer(rt, project, dataset, readers[dataset]))
    previous = {key: getattr(pilot, key) for key in settings}

    def summarize_screen(dataset, *args):
        result = summarize(dataset, *args)
        result['final_screen'] = final_screen(result, dataset)
        return result

    try:
        for key, value in settings.items():
            setattr(pilot, key, value)
        scoring.summarize = summarize_screen
        yield
    finally:
        scoring.summarize = summarize
        for key, value in previous.items():
            setattr(pilot, key, value)


def dispatch(runtime):
    rt = read(runtime)
    if rt['run_id'] != RUN or Path(rt['run_root']) != Path(rt['project'])/'runs'/RUN:
        raise ValueError('Expected the registered independent pilot output')
    with pilot_scope(rt):
        pilot.dispatch(runtime)


def worker(runtime, dataset):
    with pilot_scope(read(runtime)):
        pilot.worker(runtime, dataset)


def publish(repo, output, context, ssh_config, gpu):
    from experiments.pamf_lora_main.publish import release, release_commit

    ctx = read(context)
    rt = {key: ctx[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    parents = (FUSION, LORA_GAIN, WISIG_PARENT, WISIG_CACHE, pilot.archived.RUN,
               '20261123-phase1-wisig-r69-paired-main-m6-r01')
    release_refs = (source.REFERENCE, '20261122-phase1-lora-full-aligned-data-r01-release')
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo), gpu=gpu,
              release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN),
              external_releases=[str(runs/name) for name in parents]+[str(releases/name) for name in release_refs])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'worker'):
        command = actions.add_parser(action)
        command.add_argument('runtime', type=Path)
        if action == 'worker':
            command.add_argument('dataset', choices=tuple(pilot.ROWS))
    launch = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        launch.add_argument('--'+field, required=True, type=Path)
    launch.add_argument('--gpu', type=int, required=True)
    for action, specific in (('score-lora', ('dataset', 'controls-root')), ('score-wisig', ('project',))):
        command = actions.add_parser(action)
        for field in ('root', *specific, 'output'):
            command.add_argument('--'+field, required=True, type=Path)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action.startswith('score'):
        if os.environ.get('CUDA_VISIBLE_DEVICES') not in ('', '-1') or args['output'].exists():
            parser.error('Independent CPU scoring requires an unused output root')
        with pilot_scope():
            (scoring.score_lora if action == 'score-lora' else scoring.score_wisig)(**args)
    else:
        {'publish': publish, 'dispatch': dispatch, 'worker': worker}[action](**args)
