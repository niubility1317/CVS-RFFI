"""Wait for a complete R17 replacement pair before independent scoring."""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path, PurePosixPath

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_r17_pair_formal as formal
from experiments.pamf_lora_main import shared_scratch_score_dispatch as base


def run_id(variant):
    return f'20261130-phase1-shared-{variant}-r17-formal-score-s2026112979-r02'


@contextmanager
def scope(variant):
    old = os.environ.get('SHARED_R17_PAIR_VARIANT')
    try:
        os.environ['SHARED_R17_PAIR_VARIANT'] = variant
        with formal.scope(variant):
            yield
    finally:
        if old is None:
            os.environ.pop('SHARED_R17_PAIR_VARIANT', None)
        else:
            os.environ['SHARED_R17_PAIR_VARIANT'] = old


def publish(repo, output, context, ssh_config, variant):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    exposure = project/'local_artifacts'/'shared_exposed_complementarity_20261129'/'formal_exposure.json'
    run = run_id(variant)
    rt.update(run_id=run, variant=variant, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{run}-release'), run_root=str(runs/run),
              exposure_file=str(exposure), scorer_module='experiments.pamf_lora_main.shared_r17_pair_score',
              external_releases=[str(runs/formal.VARIANTS[variant]['formal']), str(exposure)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    pub.add_argument('--variant', choices=tuple(formal.VARIANTS), required=True)
    local = actions.add_parser('watch-local')
    for field in ('ssh-config', 'local-root', 'dataset', 'exposure-file'):
        local.add_argument('--'+field, type=Path, required=True)
    local.add_argument('--prediction-remote', required=True)
    local.add_argument('--variant', choices=tuple(formal.VARIANTS), required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    variant = args['variant'] if action in ('publish', 'watch-local') else read(args['runtime'])['variant']
    if action == 'watch-local':
        args.pop('variant')
    with scope(variant):
        {'dispatch': base.dispatch, 'publish': publish, 'watch-local': base.watch_local}[action](**args)
