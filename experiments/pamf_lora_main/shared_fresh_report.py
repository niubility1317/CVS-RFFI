"""Collect truth-last scores and source costs for one fresh shared pair."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import time

from experiments.pamf_lora_main import shared_extended_report as report
from experiments.pamf_lora_main import shared_retrain_pair as fresh


@contextmanager
def report_scope(variant):
    saved = report.RUN, report.SEED, report.STEPS, report.BATCH
    try:
        _, steps, batch, _ = fresh.MODELS[variant]
        report.RUN, report.SEED, report.STEPS, report.BATCH = fresh.run_id(variant, 'train'), fresh.SEED, steps, batch
        yield
    finally:
        report.RUN, report.SEED, report.STEPS, report.BATCH = saved


def watch(variant, ssh_config, local_score_root, output):
    project = '/home/szu2070436088/2510044040/CV-SincNet'
    runs = {phase: f'{project}/runs/{fresh.run_id(variant, phase)}' for phase in ('train', 'score', 'latency')}
    output.mkdir(parents=True, exist_ok=False)
    flags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
    connection = ['-F', str(ssh_config), '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']
    errors = 0
    while True:
        try:
            local = json.loads((local_score_root/'state.json').read_text(encoding='utf-8-sig'))
            states = {}
            for phase, run in runs.items():
                proc = subprocess.run(['ssh', *connection, 'N607', 'cat', run+'/state.json'], check=True,
                                      capture_output=True, text=True, timeout=30, creationflags=flags)
                states[phase] = json.loads(proc.stdout)
            errors = 0
        except (FileNotFoundError, json.JSONDecodeError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
            errors += 1
            if errors >= 5:
                raise
            time.sleep(30)
            continue
        if local.get('status') == 'FAILED' or any(s.get('status') == 'FAILED' for s in states.values()):
            raise RuntimeError('A prerequisite run failed; report remains incomplete')
        if (local.get('status') == 'LORA_SCORED' and local.get('truth_last') is True and
            states['score'].get('status') == 'WISIG_SCORED_LORA_LOCAL_PENDING' and
            states['train'].get('status') == 'SOURCE_FROZEN' and states['latency'].get('status') == 'COMPLETE'):
            break
        time.sleep(30)
    files = {'wisig-score.json': runs['score']+'/wisig/scores.json',
             'lora-fit.json': runs['train']+'/lora/fit.json', 'wisig-fit.json': runs['train']+'/wisig/fit.json',
             'lora-latency.json': runs['latency']+'/lora.json', 'wisig-latency.json': runs['latency']+'/wisig.json'}
    for filename, remote in files.items():
        subprocess.run(['scp', *connection, 'N607:'+remote, str(output/filename)], check=True,
                       timeout=120, creationflags=flags)
    load = lambda path: json.loads(path.read_text(encoding='utf-8-sig'))
    scores = {'lora': load(local_score_root/'lora'/'scores.json'), 'wisig': load(output/'wisig-score.json')}
    proofs = {dataset: load(output/(dataset+'-fit.json')) for dataset in ('lora', 'wisig')}
    latencies = {dataset: load(output/(dataset+'-latency.json')) for dataset in ('lora', 'wisig')}
    detail = ('逐频实增益作用于相位对齐的接收与物理解之间的差值。' if variant == 'innovation'
              else '逐频实增益作用于物理解的频谱；使用扩展的源域训练预算。')
    with report_scope(variant):
        report.render(scores, proofs, output/'analysis', latencies=latencies, method_detail=detail)
    print('FRESH_REPORT_COMPLETE', variant, output/'analysis', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=tuple(fresh.MODELS), required=True)
    for field in ('ssh-config', 'local-score-root', 'output'):
        parser.add_argument('--'+field, type=Path, required=True)
    watch(**vars(parser.parse_args()))
