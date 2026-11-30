"""Run direct feedback/terminal scoring after both formal matrices freeze."""

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main.unified_phase_feedback_pair_score import MODES
from experiments.pamf_lora_main.unified_phase_feedback_train import SEED, run_id, write_atomic


RUN = f'20261130-phase1-unified-phase-pair-score-s{SEED}-r01'
MODULE = 'experiments.pamf_lora_main.unified_phase_feedback_pair_dispatch'
SCORER = 'experiments.pamf_lora_main.unified_phase_feedback_pair_score'
FROZEN = 'ALL_FORMAL_PREDICTIONS_FROZEN'
POLL_SECONDS = 30


def formal_roots(project):
    return {arm: project / 'runs' / run_id(arm, 'formal') for arm in MODES}


def both_frozen(states):
    for arm in MODES:
        if states[arm].get('status') == 'FAILED':
            raise RuntimeError(f'{arm} formal prediction failed; truth stays closed')
    return all(states[arm].get('status') == FROZEN and
               states[arm].get('target_truth_read') is False for arm in MODES)


def wait_remote(roots):
    while True:
        states = {}
        for arm, root in roots.items():
            try:
                states[arm] = read(root / 'state.json')
            except FileNotFoundError:
                states[arm] = {}
        if both_frozen(states):
            return
        time.sleep(POLL_SECONDS)


def wait_local(connection, flags, roots):
    # One short SSH read for the two atomic state files, without accessing prediction data or truth.
    paths = {arm: str(root / 'state.json') for arm, root in roots.items()}
    command = f'''import json
from pathlib import Path
states = {{}}
for arm, name in {paths!r}.items():
    try:
        states[arm] = json.loads(Path(name).read_text(encoding='utf-8'))
    except FileNotFoundError:
        states[arm] = {{}}
print(json.dumps(states))
'''
    failures = 0
    while True:
        try:
            result = subprocess.run(['ssh', *connection, '-T', 'N607', 'python3 -'], input=command,
                                    check=True, text=True, capture_output=True, timeout=30,
                                    creationflags=flags)
            states = json.loads(result.stdout)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError):
            failures += 1
            if failures >= 5:
                raise
        else:
            failures = 0
            if both_frozen(states):
                return
        time.sleep(POLL_SECONDS)


def run_score(action, root, roots, exposure_file, truth_handle):
    output = root / action
    command = [sys.executable, '-u', '-m', SCORER, action, '--terminal-root', str(roots['terminal']),
               '--feedback-root', str(roots['feedback']), '--exposure-file', str(exposure_file),
               '--output', str(output), '--project' if action == 'wisig' else '--dataset', str(truth_handle)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    with (root / f'{action}-score.log').open('x', encoding='utf-8') as log:
        subprocess.run(command, env=env, stdin=subprocess.DEVNULL, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    value = read(output / 'scores.json')
    if value.get('status') != 'ANALYZED' or value.get('dataset') != action or value.get('truth_last') is not True:
        raise ValueError(f'Incomplete independent {action} score')


def dispatch(runtime):
    rt = read(runtime)
    root, project = Path(rt['run_root']), Path(rt['project'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected registered CPU score run root')
    root.mkdir(exist_ok=False)
    state = root / 'state.json'
    roots = formal_roots(project)
    write_atomic(state, dict(status='WAIT_ALL_FORMAL_PREDICTIONS', truth_read=False))
    started = False
    try:
        wait_remote(roots)
        write_atomic(state, dict(status='WISIG_INDEPENDENT_SCORING', truth_read=None))
        started = True
        run_score('wisig', root, roots, rt['exposure_file'], project)
    except Exception as error:
        write_atomic(state, dict(status='FAILED', truth_read=None if started else False, error=str(error)))
        raise
    write_atomic(state, dict(status='WISIG_SCORED', truth_read=True, truth_last=True))


def watch_local(ssh_config, project, local_root, dataset, exposure_file):
    local_root.mkdir(parents=True, exist_ok=False)
    state = local_root / 'state.json'
    roots = formal_roots(project)
    connection = ['-F', str(ssh_config), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    write_atomic(state, dict(status='WAIT_ALL_FORMAL_PREDICTIONS', truth_read=False))
    started = False
    try:
        wait_local(connection, flags, roots)
        write_atomic(state, dict(status='COPYING_FROZEN_PREDICTIONS', truth_read=False))
        local_predictions = {}
        for arm, root in roots.items():
            dest = local_root / 'predictions' / arm
            dest.mkdir(parents=True, exist_ok=False)
            entries = [f'N607:{root / name}' for name in ('state.json', 'lora', 'wisig')]
            subprocess.run(['scp', *connection, '-r', *entries, str(dest)], timeout=3600,
                           creationflags=flags, check=True)
            local_predictions[arm] = dest
        write_atomic(state, dict(status='LORA_INDEPENDENT_SCORING', truth_read=None))
        started = True
        run_score('lora', local_root, local_predictions, exposure_file, dataset)
    except Exception as error:
        write_atomic(state, dict(status='FAILED', truth_read=None if started else False, error=str(error)))
        raise
    write_atomic(state, dict(status='LORA_SCORED', truth_read=True, truth_last=True))


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit

    source = read(context)
    project = PurePosixPath(source['project'])
    exposure = project / 'local_artifacts' / 'shared_exposed_complementarity_20261129' / 'formal_exposure.json'
    rt = dict(project=str(project), python=source['python'], frozen_sources={}, run_id=RUN, runner=MODULE,
              code_commit=release_commit(repo), release_root=str(project / 'releases' / f'{RUN}-release'),
              run_root=str(project / 'runs' / RUN), exposure_file=str(exposure),
              external_releases=[str(root) for root in formal_roots(project).values()] + [str(exposure)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    remote = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        remote.add_argument('--' + field, type=Path, required=True)
    local = actions.add_parser('watch-local')
    for field in ('ssh-config', 'local-root', 'dataset', 'exposure-file'):
        local.add_argument('--' + field, type=Path, required=True)
    local.add_argument('--project', type=PurePosixPath, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'publish': publish, 'watch-local': watch_local}[action](**args)


if __name__ == '__main__':
    main()
