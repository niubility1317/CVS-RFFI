"""Release a resource-only takeover of the existing CIS comparison queue."""
import argparse
from pathlib import Path, PurePosixPath

from experiments.cric_dura_comparison.io import read
from .cis_comparison_run import RUN as ORIGINAL_RUN
from .publish import release, release_commit


RECOVERY_RUN = '20261204-phase1-lora-cis-parallel-control-r02'


def publish(repo, output, context, ssh_config):
    ctx = read(context)
    project = PurePosixPath(ctx['project'])
    previous = project / 'releases' / f'{ORIGINAL_RUN}-release' / 'runtime.json'
    rt = dict(project=str(project), python=ctx['python'], frozen_sources={},
              run_id=RECOVERY_RUN, code_commit=release_commit(repo),
              runner='experiments.pamf_lora_main.cis_parallel_takeover',
              release_root=str(project / 'releases' / f'{RECOVERY_RUN}-release'),
              run_root=str(project / 'runs' / RECOVERY_RUN), original_runtime=str(previous),
              original_controller_pid=1457760, external_releases=[str(previous)],
              allowed_gpus=[2, 3, 6, 4, 7, 0, 1, 5], max_workers=7)
    release(repo, output, rt, ssh_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for field in ('repo', 'output', 'context', 'ssh-config'):
        parser.add_argument(f'--{field}', type=Path, required=True)
    publish(**vars(parser.parse_args()))
