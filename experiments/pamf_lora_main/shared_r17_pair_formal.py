"""Formal predictions pairing existing LoRa and source-qualified WiSig retraining."""
import argparse
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_distilled_formal as previous
from experiments.pamf_lora_main import shared_extended_train as extended
from experiments.pamf_lora_main import shared_innovation_train as innovation
from experiments.pamf_lora_main.shared_innovation_model import SharedInnovationDura
from experiments.pamf_lora_main.shared_scratch_relaxed_model import ScratchRelaxedDuraRealGain

VARIANTS = {
    'extended': dict(candidate=extended, model=ScratchRelaxedDuraRealGain,
                     wisig='20261130-phase1-shared-extended-wisig-r17-s2026112979-r02',
                     formal='20261130-phase1-shared-extended-r17-formal-s2026112979-r02'),
    'innovation': dict(candidate=innovation, model=SharedInnovationDura,
                       wisig='20261130-phase1-shared-innovation-wisig-r17-s2026112979-r02',
                       formal='20261130-phase1-shared-innovation-r17-formal-s2026112979-r02'),
}
ACTIVE = None
WISIG_RUN = None
base = previous.base


def checkpoint_folder(project, dataset):
    if ACTIVE is None or dataset not in ('lora', 'wisig'):
        raise ValueError('Expected registered pair and dataset')
    config = VARIANTS[ACTIVE]
    return project/'runs'/(config['candidate'].RUN if dataset == 'lora' else config['wisig'])/dataset


def load_candidate(project, dataset):
    config = VARIANTS[ACTIVE]
    proof = read(checkpoint_folder(project, dataset)/'fit.json')
    expected_teacher = 'LoRa native real gain' if dataset == 'lora' else 'WiSig source-selected R17'
    if proof.get('architecture') != config['model'].__name__ or proof.get('restoration_teacher') != expected_teacher:
        raise ValueError('Wrong architecture or source-qualified restoration teacher')
    return previous.load_candidate(project, dataset)


@contextmanager
def scope(variant=None):
    global ACTIVE, WISIG_RUN
    variant = ACTIVE if variant is None else variant
    if variant not in VARIANTS:
        raise ValueError('Expected a registered R17 replacement pair')
    config = VARIANTS[variant]
    old_local = ACTIVE, WISIG_RUN
    old = (previous.RUN, previous.WISIG_RUN, previous.candidate, previous.__spec__,
           previous.ScratchRelaxedDuraRealGain, previous.checkpoint_folder)
    try:
        ACTIVE, WISIG_RUN = variant, config['wisig']
        previous.RUN, previous.WISIG_RUN = config['formal'], config['wisig']
        previous.candidate, previous.__spec__ = config['candidate'], __spec__
        previous.ScratchRelaxedDuraRealGain, previous.checkpoint_folder = config['model'], checkpoint_folder
        with previous.scope():
            saved_loader = base.load_candidate
            try:
                base.load_candidate = load_candidate
                yield
            finally:
                base.load_candidate = saved_loader
    finally:
        (previous.RUN, previous.WISIG_RUN, previous.candidate, previous.__spec__,
         previous.ScratchRelaxedDuraRealGain, previous.checkpoint_folder) = old
        ACTIVE, WISIG_RUN = old_local


def publish(repo, output, context, ssh_config, variant):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    config = VARIANTS[variant]
    run = config['formal']
    rt.update(run_id=run, variant=variant, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{run}-release'), run_root=str(runs/run), allowed_gpus=[3, 7], cpu_workers=4,
              external_releases=[str(runs/config['candidate'].RUN), str(runs/config['wisig']),
                                 str(runs/base.BASELINE),
                                 str(releases/'20261122-phase1-lora-full-aligned-data-r01-release'/'data'/'target'),
                                 str(runs/'20261123-phase1-wisig-r69-paired-main-m6-r01')])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for phase in ('dispatch', 'worker'):
        child = actions.add_parser(phase)
        child.add_argument('runtime', type=Path)
        if phase == 'worker':
            child.add_argument('dataset', choices=('lora', 'wisig'))
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    pub.add_argument('--variant', choices=tuple(VARIANTS), required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    variant = args['variant'] if action == 'publish' else read(args['runtime'])['variant']
    with scope(variant):
        {'dispatch': previous.dispatch, 'worker': base.worker, 'publish': publish}[action](**args)
