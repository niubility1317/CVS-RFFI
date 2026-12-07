"""Publish and independently score the STAR B W24-input experiment."""
import argparse
from pathlib import Path, PurePosixPath

from experiments.cric_dura_comparison.io import read
from .full_packet_publish import DATA_RUN
from .publish import release, release_commit
from .ra_author_pl_delivery import watch_score as score_frozen_rows
from .star_b_w24_input import RUN


def publish(repo, output, context, ssh_config):
    ctx = read(context)
    project = PurePosixPath(ctx['project'])
    data = project / 'releases' / f'{DATA_RUN}-release' / 'data'
    satellite = project / 'runs/20261204-phase1-lora-author-w24sat-pl-m3-r01'
    u_satellite = project / 'runs/20261204-phase1-lora-cis-comparisons-pl-m18-r01'
    w24_source = project / 'runs/20261125-phase1-lora-pamf-tri-clean-nativewide98-m2-r01/clean_cache/384-all8-nativeedges24'
    w24_satellite = project / 'runs/20261125-phase1-lora-pamf-w24-sat-aug-s2026092702-r01'
    external = [str(satellite/'satellite_source.json'), str(satellite/'L_s_satellite_raw.npy'),
                str(u_satellite/'star_u_satellite_source.json'), str(u_satellite/'U_s_satellite_raw.npy'),
                str(w24_source/'complete.json'), *(str(w24_source/f'{role}.npy') for role in ('L_s','U_s','V')),
                str(w24_satellite/'satellite_source.json'), str(w24_satellite/'L_s_satellite.npy'),
                ctx['ibrff_model_root'], ctx['sdg_model_root']]
    runtime = dict(project=str(project), python=ctx['python'], frozen_sources={}, run_id=RUN,
        code_commit=release_commit(repo), runner='experiments.pamf_lora_main.star_b_w24_input',
        release_root=str(project/'releases'/f'{RUN}-release'), run_root=str(project/'runs'/RUN),
        source_root=str(data/'source'), target_root=str(data/'target'), satellite_root=str(satellite),
        u_satellite_root=str(u_satellite), ibrff_model_root=ctx['ibrff_model_root'],
        sdg_model_root=ctx['sdg_model_root'], external_releases=external,
        allowed_gpus=[0, 6, 2, 1, 7, 3, 5], max_compute_processes=8, min_free_mib=8000)
    return release(repo, output, runtime, ssh_config)


def watch_score(submit, ssh_config, dataset, output):
    return score_frozen_rows(submit, ssh_config, dataset, output, run_id=RUN, variants=('star_b',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest='kind', required=True)
    for name, fields in (('publish', ('repo','output','context','ssh-config')),
                         ('watch-score', ('submit','ssh-config','dataset','output'))):
        action = actions.add_parser(name)
        for field in fields:
            action.add_argument(f'--{field}', type=Path, required=True)
    arguments = vars(parser.parse_args())
    kind = arguments.pop('kind')
    {'publish':publish, 'watch-score':watch_score}[kind](**arguments)
