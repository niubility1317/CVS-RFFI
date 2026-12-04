"""Register the extra channel seeds without modifying the existing queue."""
import argparse
import json
from pathlib import Path

from .channel_extra_realizations import RUN, SEEDS, WORKER_MODULE
from . import channel_realizations_register as original


def create(spec):
    original.RUN = RUN
    original.SEEDS = SEEDS
    original.ROOT = f'{original.PROJECT}/runs/{RUN}'
    original.RELEASE = f'{original.PROJECT}/releases/{RUN}-release'
    original.COMMAND = f'{original.PYTHON} -u -m {WORKER_MODULE} dispatch --config {original.RELEASE}/runtime.json'
    spec = original.create(spec)
    spec['display_name'] = '论文补充：固定物理样本的另外两组新信道实现'
    spec['description'] = '在相同固定物理记录上增加两个信道种子，与原两组独立登记并配对评分。'
    spec['parent_run_ids'].append('20261204-phase1-dura-channel-repeats-m2-r01')
    spec['execution']['launch_owner'] = 'codex-dura-channel-extra-20261204'
    spec['execution']['gpu_policy'] = 'One own worker/card, three total CUDA processes including other owners, >=9000 MiB free; one CPU scorer'
    for row in spec['rows']:
        row['command'] = row['command'].replace('experiments.pamf_advisor_supplements.channel_realizations', WORKER_MODULE)
    spec['notes'].append('Additional distinct channel seeds 2026120404 and 2026120405 supplement, rather than duplicate, seeds 2026120402 and 2026120403.')
    return spec


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--template', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    template = json.loads(Path(args.template).read_text(encoding='utf-8'))
    Path(args.output).write_text(json.dumps(create(template), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
