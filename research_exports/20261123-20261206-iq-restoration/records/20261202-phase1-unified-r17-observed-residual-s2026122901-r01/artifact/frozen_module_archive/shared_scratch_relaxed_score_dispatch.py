"""Truth-last scoring relay for the packet-relaxed scratch candidate."""

import argparse
from pathlib import Path, PurePosixPath

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_scratch_score_dispatch as base
from experiments.pamf_lora_main import shared_scratch_relaxed_train as candidate
from experiments.pamf_lora_main.shared_scratch_relaxed_formal import RUN as PREDICTION

RUN = '20261129-phase1-shared-scratch-relaxed-formal-score-s2026112967-r01'


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {k: source[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    exposure = project/'local_artifacts'/'shared_exposed_complementarity_20261129'/'formal_exposure.json'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN),
              exposure_file=str(exposure), scorer_module='experiments.pamf_lora_main.shared_scratch_relaxed_score',
              external_releases=[str(runs/PREDICTION), str(exposure)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    local = actions.add_parser('watch-local')
    for field in ('ssh-config', 'local-root', 'dataset', 'exposure-file'):
        local.add_argument('--'+field, type=Path, required=True)
    local.add_argument('--prediction-remote', required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    old = base.prediction.RUN
    try:
        base.prediction.RUN = PREDICTION
        with candidate.scope():
            {'dispatch': base.dispatch, 'publish': publish, 'watch-local': base.watch_local}[action](**args)
    finally:
        base.prediction.RUN = old
