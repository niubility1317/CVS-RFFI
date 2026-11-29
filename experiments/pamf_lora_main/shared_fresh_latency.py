"""Measure source-only latency of the two fresh shared retraining pairs."""
import argparse
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_distilled_latency as latency
from experiments.pamf_lora_main import shared_retrain_pair as fresh
from experiments.pamf_lora_main import shared_r17_pair_formal as formal

MODULE = 'experiments.pamf_lora_main.shared_fresh_latency'


@contextmanager
def scope(variant):
    saved = latency.RUN, latency.candidate, latency.formal, latency.__spec__, latency.read
    candidate = SimpleNamespace(RUN=fresh.run_id(variant, 'train'))
    try:
        latency.RUN = fresh.run_id(variant, 'latency')
        latency.candidate, latency.formal = candidate, formal
        latency.__spec__, latency.read = __spec__, fresh.read_allow_inflight_state
        with fresh.formal_scope(variant), latency.scope():
            yield
    finally:
        latency.RUN, latency.candidate, latency.formal, latency.__spec__, latency.read = saved


def publish(repo, output, context, ssh_config, variant):
    from experiments.pamf_lora_main.publish import release, release_commit
    ctx = read(context)
    rt = {key: ctx[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    run = fresh.run_id(variant, 'latency')
    rt.update(run_id=run, variant=variant, runner=MODULE, code_commit=release_commit(repo),
              release_root=str(project/'releases'/f'{run}-release'), run_root=str(project/'runs'/run),
              allowed_gpus=[0, 5], external_releases=[str(project/'runs'/fresh.run_id(variant, 'train'))])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'worker'):
        child = actions.add_parser(action)
        child.add_argument('runtime', type=Path)
        if action == 'worker':
            child.add_argument('dataset', choices=('lora', 'wisig'))
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    pub.add_argument('--variant', choices=tuple(fresh.MODELS), required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    variant = args['variant'] if action == 'publish' else read(args['runtime'])['variant']
    with scope(variant):
        {'dispatch': latency.dispatch, 'worker': latency.base.worker, 'publish': publish}[action](**args)


if __name__ == '__main__':
    main()
