"""Release the CIS comparisons and score each completed prediction row."""
import argparse
import json
from pathlib import Path, PurePosixPath
import shlex
import statistics
import subprocess
import time

from experiments.cric_dura_comparison.io import read, write
from .cis_comparison_models import METHODS
from .cis_comparison_run import RUN
from .full_packet_publish import DATA_RUN
from .publish import release, release_commit
from .ra_author_pl_delivery import receive_row, score_row


def expected_seeds(state):
    seeds = state.get('requested_seeds', [2026092701, 2026092702, 2026092703])
    if not seeds or len(set(seeds)) != len(seeds) or any(seed not in (2026092701, 2026092702, 2026092703) for seed in seeds):
        raise ValueError('Unexpected requested comparison seeds')
    return sorted(seeds)


def publish(repo, output, context, ssh_config):
    ctx = read(context)
    project = PurePosixPath(ctx['project'])
    native = project / 'releases' / f'{DATA_RUN}-release' / 'data'
    satellite = project / 'runs' / '20261204-phase1-lora-author-w24sat-pl-m3-r01'
    channel = PurePosixPath(ctx['frozen_sources']['G']) / 'code'
    ib = project / 'releases' / '20261019-phase1-ibrff-author-manysig-s2023-r02' / 'model_source'
    sdg = project / 'releases' / '20261019-phase1-sdg-author-wisig-s2023-r01' / 'model_source'
    rt = dict(project=str(project), python=ctx['python'], frozen_sources={},
              run_id=RUN, code_commit=release_commit(repo),
              runner='experiments.pamf_lora_main.cis_comparison_run',
              release_root=str(project / 'releases' / f'{RUN}-release'),
              run_root=str(project / 'runs' / RUN), source_root=str(native / 'source'),
              target_root=str(native / 'target'), satellite_root=str(satellite), channel_code=str(channel),
              ibrff_model_root=str(ib), sdg_model_root=str(sdg), cpu_workers=6,
              external_releases=[str(satellite / 'satellite_source.json'),
                                 str(satellite / 'L_s_satellite_raw.npy'), str(channel), str(ib), str(sdg)],
              allowed_gpus=[2, 6, 4, 7, 0, 1, 3, 5], max_compute_processes=4, max_workers=3)
    release(repo, output, rt, ssh_config)


def watch_score(submit, ssh_config, dataset, output):
    root = PurePosixPath(read(submit)['run_root'])
    if not root.is_absolute() or root.name != RUN or root.parent.name != 'runs':
        raise ValueError('Unexpected comparison run root')
    if not (dataset / 'multiple_receiver_test.zip').is_file():
        raise FileNotFoundError('Separate truth archive required for independent scoring')
    output.mkdir(parents=True, exist_ok=True)
    conn = ['ssh', '-F', str(ssh_config), '-T', '-o', 'BatchMode=yes',
            '-o', 'ConnectTimeout=10', 'N607']
    errors = 0
    while True:
        try:
            raw = subprocess.check_output([*conn, f'cat {shlex.quote(str(root))}/state.json'], timeout=20)
            state = json.loads(raw.decode('utf-8'))
            errors = 0
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError):
            errors += 1
            if errors >= 3:
                raise
            time.sleep(20)
            continue
        for row_id in state.get('completed', []):
            method, raw_seed = row_id.split('-', 1)
            seed = int(raw_seed)
            if method not in METHODS or seed not in (2026092701, 2026092702, 2026092703):
                raise ValueError('Unexpected completed comparison row')
            score_file = output / f'scores-{row_id}.json'
            if not score_file.exists():
                row = receive_row(conn, root, output, row_id)
                result = score_row(row, seed, method, dataset, output, run_id=RUN)
                write(score_file, result)
                print('CIS_SCORED', row_id, result['correct'], '/', result['n'], flush=True)
        if state['status'] == 'FAILED':
            raise RuntimeError(state['error'])
        if state['status'] in ('FINISHED', 'PARTIAL_FAILED'):
            summary = dict(status='SCORED_COMPLETE' if state['status'] == 'FINISHED' else 'SCORED_PARTIAL',
                           run_id=RUN, methods={}, failed=state.get('failed', {}),
                           source_decisions=state.get('source_decisions', {}), requested_seeds=expected_seeds(state))
            for method in METHODS:
                rows = [read(path) for path in sorted(output.glob(f'scores-{method}-*.json'))]
                if sorted(row['seed'] for row in rows) != summary['requested_seeds']:
                    summary['status'] = 'SCORED_PARTIAL'
                if rows:
                    acc, f1 = [row['accuracy'] for row in rows], [row['macro_f1'] for row in rows]
                    summary['methods'][method] = dict(seeds=[row['seed'] for row in rows],
                        accuracy_mean=statistics.mean(acc), accuracy_sample_sd=statistics.stdev(acc) if len(acc) > 1 else None,
                        macro_f1_mean=statistics.mean(f1), macro_f1_sample_sd=statistics.stdev(f1) if len(f1) > 1 else None,
                        results=rows)
            write(output / 'summary.json', summary)
            print('CIS_SCORES_FINISHED', summary['status'], flush=True)
            return
        time.sleep(30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest='kind', required=True)
    for command, fields in (('publish', ('repo', 'output', 'context', 'ssh-config')),
                            ('watch-score', ('submit', 'ssh-config', 'dataset', 'output'))):
        action = actions.add_parser(command)
        for field in fields:
            action.add_argument(f'--{field}', type=Path, required=True)
    arguments = vars(parser.parse_args())
    action = arguments.pop('kind')
    {'publish': publish, 'watch-score': watch_score}[action](**arguments)
