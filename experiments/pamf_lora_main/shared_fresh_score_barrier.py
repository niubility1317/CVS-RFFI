"""Score fresh candidates only after both preregistered matrices are frozen."""
import argparse
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import time

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_retrain_pair as fresh
from experiments.pamf_lora_main import shared_scratch_score_dispatch as score

MODULE = 'experiments.pamf_lora_main.shared_fresh_score_barrier'


def score_run(variant):
    return f'20261130-phase1-shared-{variant}-fresh-scorebarrier-s{fresh.SEED}-r02'


def all_frozen(states):
    if set(states) != set(fresh.MODELS):
        raise ValueError('Both preregistered candidates are required')
    if any(value.get('status') == 'FAILED' for value in states.values()):
        raise RuntimeError('A preregistered candidate prediction failed; truth stays closed')
    return all(value.get('status') == 'ALL_FORMAL_PREDICTIONS_FROZEN' and
               value.get('target_truth_read') is False for value in states.values())


def await_remote(project):
    roots = {variant: Path(project)/'runs'/fresh.run_id(variant, 'formal')/'state.json'
             for variant in fresh.MODELS}
    while not all_frozen({key: fresh.read_allow_inflight_state(path) for key, path in roots.items()}):
        time.sleep(30)


def await_local(ssh_config, project):
    roots = {variant: f'{project}/runs/{fresh.run_id(variant, "formal")}/state.json' for variant in fresh.MODELS}
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    connection = ['-F', str(ssh_config), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']
    errors = 0
    while True:
        try:
            states = {}
            for variant, path in roots.items():
                result = subprocess.run(['ssh', *connection, 'N607', 'cat', path], check=True, text=True,
                                        capture_output=True, timeout=30, creationflags=flags)
                states[variant] = json.loads(result.stdout)
            errors = 0
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError):
            errors += 1
            if errors >= 5:
                raise
            time.sleep(30)
            continue
        if all_frozen(states):
            return
        time.sleep(30)


def dispatch(runtime):
    rt = read(runtime)
    await_remote(rt['project'])
    os.environ['SHARED_R17_PAIR_VARIANT'] = rt['variant']
    with fresh.formal_scope(rt['variant']):
        saved = score.read
        try:
            score.read = fresh.read_allow_inflight_state
            score.dispatch(runtime)
        finally:
            score.read = saved


def watch_local(variant, ssh_config, prediction_remote, local_root, dataset, exposure_file):
    project = '/home/szu2070436088/2510044040/CV-SincNet'
    if local_root.exists():
        raise FileExistsError(f'Local scoring root already exists: {local_root}')
    try:
        await_local(ssh_config, project)
    except Exception as error:
        local_root.mkdir(parents=True, exist_ok=False)
        write(local_root/'state.json', dict(status='FAILED', truth_read=False, error=str(error)))
        raise
    with fresh.formal_scope(variant):
        score.watch_local(ssh_config, prediction_remote, local_root, dataset, exposure_file)


def publish(repo, output, context, ssh_config, variant):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    run = score_run(variant)
    exposure = project/'local_artifacts'/'shared_exposed_complementarity_20261129'/'formal_exposure.json'
    rt.update(run_id=run, variant=variant, runner=MODULE, code_commit=release_commit(repo),
              release_root=str(project/'releases'/f'{run}-release'), run_root=str(project/'runs'/run),
              exposure_file=str(exposure), scorer_module=fresh.MODULE,
              external_releases=[str(project/'runs'/fresh.run_id(v, 'formal')) for v in fresh.MODELS]+[str(exposure)])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    pub.add_argument('--variant', choices=tuple(fresh.MODELS), required=True)
    local = actions.add_parser('watch-local')
    for field in ('ssh-config', 'local-root', 'dataset', 'exposure-file'):
        local.add_argument('--'+field, type=Path, required=True)
    local.add_argument('--prediction-remote', required=True)
    local.add_argument('--variant', choices=tuple(fresh.MODELS), required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'publish': publish, 'watch-local': watch_local}[action](**args)


if __name__ == '__main__':
    main()
