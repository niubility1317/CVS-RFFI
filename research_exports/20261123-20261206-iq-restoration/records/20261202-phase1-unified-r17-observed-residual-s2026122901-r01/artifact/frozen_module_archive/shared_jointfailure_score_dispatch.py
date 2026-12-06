"""Wait for the fixed formal matrix, then run independent truth-side scorers."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

from experiments.cric_dura_comparison.io import read, write

RUN = '20261129-phase1-shared-jointfailure-formal-score-s2026112957-r01'
PREDICTIONS = '20261129-phase1-shared-jointfailure-formal-s2026112957-r03'


def dispatch(runtime):
    rt = read(runtime)
    root, project = Path(rt['run_root']), Path(rt['project'])
    root.mkdir(exist_ok=False)
    prediction = project/'runs'/PREDICTIONS
    try:
        while True:
            state = read(prediction/'state.json')
            if state['status'] == 'FAILED':
                raise RuntimeError('Formal prediction failed; truth remains closed')
            if state['status'] == 'ALL_FORMAL_PREDICTIONS_FROZEN' and state.get('target_truth_read') is False:
                break
            write(root/'state.json', dict(status='WAIT_ALL_FORMAL_PREDICTIONS', truth_read=False), exclusive=False)
            time.sleep(30)
        write(root/'state.json', dict(status='WISIG_INDEPENDENT_SCORING', truth_read=False), exclusive=False)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        command = [sys.executable, '-u', '-m', 'experiments.pamf_lora_main.shared_jointfailure_formal_score',
                   'wisig', '--root', str(prediction), '--project', str(project),
                   '--exposure-file', rt['exposure_file'], '--output', str(root/'wisig')]
        with (root/'wisig-score.log').open('x', encoding='utf-8') as out:
            result = subprocess.run(command, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'Independent WiSig scorer failed: {result.returncode}')
        result = read(root/'wisig'/'scores.json')
        if result.get('status') != 'ANALYZED' or result.get('truth_last') is not True:
            raise ValueError('Independent WiSig score is incomplete')
        write(root/'state.json', dict(status='WISIG_SCORED_LORA_LOCAL_PENDING', truth_last=True,
              lora_score='independent local truth-side watcher'), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {k: source[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    exposure = project/'local_artifacts'/'shared_exposed_complementarity_20261129'/'formal_exposure.json'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
        release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN),
        exposure_file=str(exposure), external_releases=[str(runs/PREDICTIONS), str(exposure)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def watch_local(ssh_config, prediction_remote, local_root, dataset, exposure_file):
    from experiments.pamf_lora_main.shared_jointfailure_formal_score import score_lora
    local_root.mkdir(parents=True, exist_ok=False)
    state_file = local_root/'state.json'
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    connection = ['-F', str(ssh_config), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']
    try:
        failures = 0
        while True:
            try:
                result = subprocess.run(['ssh', *connection, 'N607', 'cat', prediction_remote+'/state.json'],
                    capture_output=True, text=True, timeout=30, creationflags=flags, check=True)
                failures = 0
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
                failures += 1
                print(f'Formal state SSH check failed ({failures}/5): {error}', flush=True)
                if failures >= 5:
                    raise
                time.sleep(30)
                continue
            state = json.loads(result.stdout)
            if state['status'] == 'FAILED':
                raise RuntimeError('Formal prediction failed; local truth remains closed')
            if state['status'] == 'ALL_FORMAL_PREDICTIONS_FROZEN' and state.get('target_truth_read') is False:
                break
            write(state_file, dict(status='WAIT_ALL_FORMAL_PREDICTIONS', truth_read=False), exclusive=False)
            time.sleep(30)
        destination = local_root/'predictions'
        subprocess.run(['scp', *connection, '-r', 'N607:'+prediction_remote, str(destination)],
                       timeout=3600, creationflags=flags, check=True)
        score_lora(destination, dataset, exposure_file, local_root/'lora')
        value = read(local_root/'lora'/'scores.json')
        if value.get('status') != 'ANALYZED' or value.get('truth_last') is not True:
            raise ValueError('Independent LoRa score is incomplete')
        write(state_file, dict(status='LORA_SCORED', truth_last=True), exclusive=False)
    except Exception as error:
        write(state_file, dict(status='FAILED', error=str(error)), exclusive=False)
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    child = actions.add_parser('dispatch')
    child.add_argument('runtime', type=Path)
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    local = actions.add_parser('watch-local')
    for field in ('ssh-config','local-root','dataset','exposure-file'):
        local.add_argument('--'+field, type=Path, required=True)
    local.add_argument('--prediction-remote', required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'publish': publish, 'watch-local': watch_local}[action](**args)
