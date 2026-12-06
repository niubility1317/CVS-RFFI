"""Release and independently score LoRa author PL with W24 source augmentation."""
import argparse
from pathlib import Path, PurePosixPath

from experiments.cric_dura_comparison.io import read
from .full_packet_publish import DATA_RUN
from .publish import release, release_commit
from .ra_author_pl_delivery import watch_score
from .ra_author_w24sat_pl095 import RUN


def publish(repo, output, context, ssh_config):
    ctx = read(context)
    project = PurePosixPath(ctx['project'])
    source = project / 'releases' / f'{DATA_RUN}-release' / 'data'
    channel_code = PurePosixPath(ctx['frozen_sources']['G']) / 'code'
    reference = project / 'runs' / '20261125-phase1-lora-pamf-w24-sat-aug-s2026092702-r01' / 'L_s_satellite.npy'
    rt = dict(project=str(project), python=ctx['python'], frozen_sources={},
              run_id=RUN, code_commit=release_commit(repo),
              runner='experiments.pamf_lora_main.ra_author_w24sat_pl095',
              release_root=str(project / 'releases' / f'{RUN}-release'),
              run_root=str(project / 'runs' / RUN),
              source_root=str(source / 'source'), target_root=str(source / 'target'),
              channel_code=str(channel_code), reference_satellite=str(reference), cpu_workers=6,
              external_releases=[str(project / 'runs' / '20261204-phase1-lora-author-w24sat-pl-m3-r01' / 'satellite_source.json'),
                  str(project / 'runs' / '20261204-phase1-lora-author-w24sat-pl-m3-r01' / 'L_s_satellite_raw.npy')],
              allowed_gpus=[1], max_compute_processes=8)
    release(repo, output, rt, ssh_config)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest='kind', required=True)
    for command, fields in (('publish', ('repo', 'output', 'context', 'ssh-config')),
                            ('watch-score', ('submit', 'ssh-config', 'dataset', 'output'))):
        action = actions.add_parser(command)
        for field in fields:
            action.add_argument(f'--{field}', type=Path, required=True)
    arguments = vars(parser.parse_args())
    kind = arguments.pop('kind')
    if kind == 'publish':
        publish(**arguments)
    else:
        watch_score(**arguments, run_id=RUN, variants=('pl',))
