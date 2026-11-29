"""Truth-last scoring relay for the independently frozen scratch matrix."""

import argparse
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_scratch_formal as prediction
from experiments.pamf_lora_main import shared_scratch_formal_score as scorer

RUN = '20261129-phase1-shared-scratch-formal-score-s2026112963-r01'


def dispatch(runtime):
    rt = read(runtime)
    root, project = Path(rt['run_root']), Path(rt['project'])
    root.mkdir(exist_ok=False)
    target = project/'runs'/prediction.RUN
    try:
        while True:
            state = read(target/'state.json')
            if state['status'] == 'FAILED':
                raise RuntimeError('Scratch formal prediction failed; truth stays closed')
            if state['status'] == 'ALL_FORMAL_PREDICTIONS_FROZEN' and state.get('target_truth_read') is False:
                break
            write(root/'state.json', dict(status='WAIT_ALL_FORMAL_PREDICTIONS', truth_read=False), exclusive=False)
            time.sleep(30)
        write(root/'state.json', dict(status='WISIG_INDEPENDENT_SCORING', truth_read=False), exclusive=False)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        command = [sys.executable, '-u', '-m', rt.get('scorer_module', 'experiments.pamf_lora_main.shared_scratch_formal_score'),
                   'wisig', '--root', str(target), '--project', str(project),
                   '--exposure-file', rt['exposure_file'], '--output', str(root/'wisig')]
        with (root/'wisig-score.log').open('x', encoding='utf-8') as log:
            result = subprocess.run(command, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Independent WiSig scorer failed: {result.returncode}')
        value = read(root/'wisig'/'scores.json')
        if value.get('status') != 'ANALYZED' or value.get('truth_last') is not True:
            raise ValueError('WiSig independent score incomplete')
        write(root/'state.json', dict(status='WISIG_SCORED_LORA_LOCAL_PENDING', truth_last=True), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def watch_local(ssh_config, prediction_remote, local_root, dataset, exposure_file):
    from experiments.pamf_lora_main.shared_jointfailure_score_dispatch import watch_local as original
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    old = scorer.scoring.formal.PARENT
    try:
        scorer.scoring.formal.PARENT = scorer.source_run.RUN
        return original(ssh_config, prediction_remote, local_root, dataset, exposure_file)
    finally:
        scorer.scoring.formal.PARENT = old


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {k: source[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    exposure = project/'local_artifacts'/'shared_exposed_complementarity_20261129'/'formal_exposure.json'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN),
              exposure_file=str(exposure), external_releases=[str(runs/prediction.RUN), str(exposure)])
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
    {'dispatch': dispatch, 'publish': publish, 'watch-local': watch_local}[action](**args)
