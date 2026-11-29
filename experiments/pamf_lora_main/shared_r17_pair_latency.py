"""Source-only latency for the LoRa/R17-WiSig replacement pair."""
import argparse
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_distilled_latency as previous
from experiments.pamf_lora_main import shared_r17_pair_formal as formal


def run_id(variant):
    return f'20261130-phase1-shared-{variant}-r17-latency-s2026112979-r02'


@contextmanager
def scope(variant):
    old = previous.RUN, previous.candidate, previous.__spec__, previous.formal
    try:
        previous.RUN, previous.candidate, previous.__spec__, previous.formal = (
            run_id(variant), formal.VARIANTS[variant]['candidate'], __spec__, formal)
        with formal.scope(variant), previous.scope():
            yield
    finally:
        previous.RUN, previous.candidate, previous.__spec__, previous.formal = old


def publish(repo, output, context, ssh_config, variant):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    run = run_id(variant)
    config = formal.VARIANTS[variant]
    rt.update(run_id=run, variant=variant, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(project/'releases'/f'{run}-release'), run_root=str(project/'runs'/run),
              allowed_gpus=[0, 5], external_releases=[str(project/'runs'/config['candidate'].RUN),
                                                       str(project/'runs'/config['wisig'])])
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
    pub.add_argument('--variant', choices=tuple(formal.VARIANTS), required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    variant = args['variant'] if action == 'publish' else read(args['runtime'])['variant']
    with scope(variant):
        {'dispatch': previous.dispatch, 'worker': previous.base.worker, 'publish': publish}[action](**args)
