"""Publish both unified restoration arms and their dependent work together."""

import argparse
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import unified_phase_feedback_latency as latency
from experiments.pamf_lora_main import unified_phase_feedback_pair_dispatch as paired
from experiments.pamf_lora_main import unified_phase_feedback_train as training


RUN = f'20261130-phase1-unified-phase-group-s{training.SEED}-r02'
MODULE = 'experiments.pamf_lora_main.unified_phase_feedback_group'
GPUS = {'feedback': {'lora': 3, 'wisig': 5}, 'terminal': {'lora': 7, 'wisig': 6}}
LATENCY_GPU = 0


def runtimes(rt):
    project = PurePosixPath(rt['project'])
    base = {key: rt[key] for key in ('project', 'python', 'frozen_sources', 'code_commit', 'release_root')}

    def job(run, runner, **fields):
        return dict(base, run_id=run, run_root=str(project / 'runs' / run), runner=runner, **fields)

    for phase in training.PHASES:
        for variant in training.VARIANTS:
            child = job(training.run_id(variant, phase), training.MODULE, phase=phase,
                        variant=variant, gpus=GPUS[variant], cpu_workers=4)
            if phase == 'formal' and 'lora_practical_cache' in rt:
                child['lora_practical_cache'] = rt['lora_practical_cache']
            if phase == 'score':
                child.update(exposure_file=rt['exposure_file'], scorer_module=training.MODULE)
            training.validate_runtime(child)
            yield child
    benchmark = job(latency.RUN, latency.MODULE, gpu=LATENCY_GPU, training_code_commit=rt['code_commit'])
    latency.check_runtime(benchmark)
    yield benchmark
    yield job(paired.RUN, paired.MODULE, exposure_file=rt['exposure_file'])


def dispatch(runtime):
    rt = read(runtime)
    root, project = Path(rt['run_root']), Path(rt['project'])
    release = Path(rt['release_root'])
    if (rt['run_id'] != RUN or root != project / 'runs' / RUN
            or release != project / 'releases' / (RUN + '-release')
            or runtime.parent != release):
        raise ValueError('Expected the registered grouped release and run roots')
    children = tuple(runtimes(rt))
    for child in children:
        if Path(child['run_root']).exists():
            raise FileExistsError(child['run_root'])
    root.mkdir(exist_ok=False)
    controllers = root / 'controllers'
    controllers.mkdir()
    inputs = release / 'child-runtimes'
    inputs.mkdir()
    jobs, failures = {}, {}

    def publish_state(status):
        training.write_atomic(root / 'state.json', dict(
            status=status, code_commit=rt['code_commit'], failures=failures,
            children={child['run_id']: dict(pid=job.pid, exit_code=job.poll(), run_root=child['run_root'],
                        log=str(controllers / (child['run_id'] + '.log')),
                        runtime=str(inputs / (child['run_id'] + '.json')))
                      for child, job in jobs.values()}))

    publish_state('LAUNCHING')
    for child in children:
        run = child['run_id']
        try:
            child_runtime = inputs / (run + '.json')
            write(child_runtime, child)
            args = [sys.executable, '-u', '-m', child['runner'], 'dispatch', str(child_runtime)]
            with (controllers / (run + '.log')).open('x', encoding='utf-8') as log:
                job = subprocess.Popen(args, cwd=release, stdin=subprocess.DEVNULL, stdout=log,
                                       stderr=subprocess.STDOUT)
            jobs[run] = child, job
        except (OSError, ValueError) as error:
            failures[run] = str(error)
        publish_state('LAUNCHING')

    while True:
        codes = {run: job.poll() for run, (_, job) in jobs.items()}
        failures.update((run, f'Controller exited with {code}') for run, code in codes.items() if code)
        active = any(code is None for code in codes.values())
        publish_state('FAILED' if failures else ('RUNNING' if active else 'COMPLETE'))
        if not active:
            break
        time.sleep(10)
    if failures:
        raise RuntimeError(f'One or more grouped controllers failed: {failures}')


def publish(repo, output, context, ssh_config, lora_practical_cache=None):
    from experiments.pamf_lora_main.publish import release, release_commit

    source = read(context)
    rt = {key: source[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    exposure = project / 'local_artifacts' / 'shared_exposed_complementarity_20261129' / 'formal_exposure.json'
    deps = [runs / training.source.LORA_GAIN, runs / training.LORA_ACTION, runs / training.source.WISIG_CACHE,
            runs / training.WISIG_PARENT, releases / training.source.REFERENCE, runs / training.prediction.BASELINE,
            releases / '20261122-phase1-lora-full-aligned-data-r01-release' / 'data' / 'target',
            runs / '20261123-phase1-wisig-r69-paired-main-m6-r01', exposure]
    if lora_practical_cache is not None:
        cache = PurePosixPath(lora_practical_cache)
        if not cache.is_absolute():
            raise ValueError('Expected an absolute N607 path for the prepared LoRa observations')
        rt['lora_practical_cache'] = str(cache)
        deps.append(cache / 'complete.json')
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo),
              release_root=str(releases / (RUN + '-release')), run_root=str(runs / RUN),
              exposure_file=str(exposure), external_releases=list(map(str, deps)))
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    commands.add_parser('dispatch').add_argument('runtime', type=Path)
    command = commands.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        command.add_argument('--' + field, type=Path, required=True)
    command.add_argument('--lora-practical-cache')
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'publish': publish}[action](**args)


if __name__ == '__main__':
    main()
