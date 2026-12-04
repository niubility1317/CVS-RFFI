"""Register a third distinct G seed without altering the existing replica run."""
import argparse
import json
from pathlib import Path

from .f0_dura_extra import RUN, G_SEEDS, WORKER_MODULE
from . import f0_dura_replicas_register as original


def create(spec):
    original.RUN = RUN
    original.G_SEEDS = G_SEEDS
    original.ROOT = f'{original.PROJECT}/runs/{RUN}'
    original.RELEASE = f'{original.PROJECT}/releases/{RUN}-release'
    original.COMMAND = f'{original.PYTHON} -u -m {WORKER_MODULE} dispatch --config {original.RELEASE}/runtime.json'
    spec = original.create(spec)
    spec['display_name'] = '论文补充：主划分第三条独立 DURA 重训谱系'
    spec['description'] = '增加独立 G 种子 2026092704，训练八阶段并配对三个冻结 PAMF 种子。'
    spec['parent_run_ids'].append('20261204-phase1-dura-f0-replicas-m2-r01')
    spec['checkpoint']['initialization'] = 'One scratch coarse model followed by own same-contract stage ancestors; no F or target access'
    spec['execution']['launch_owner'] = 'codex-dura-f0-extra-20261204'
    spec['execution']['gpu_policy'] = 'GPU 6 only; one own worker/card, three total CUDA processes including other owners, >=16000 MiB free; one CPU scorer'
    for row in spec['rows']:
        row['command'] = row['command'].replace('experiments.pamf_advisor_supplements.f0_dura_replicas', WORKER_MODULE)
    spec['notes'][0] = 'One additional G model is trained; three evaluation rows reuse its frozen checkpoint.'
    spec['notes'][1] = 'This distinct G seed and the other registered seeds share fixed source IQ and source observation realizations.'
    return spec


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--template', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    template = json.loads(Path(args.template).read_text(encoding='utf-8'))
    Path(args.output).write_text(json.dumps(create(template), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
