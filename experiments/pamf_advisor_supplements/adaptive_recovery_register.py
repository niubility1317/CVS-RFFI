"""Register reuse-aware adaptive continuation of the advisor matrix."""
import argparse
import json
from pathlib import Path

from . import adaptive_three_seed_register as original
from .adaptive_recovery import MODULE, OLD_RUN, PARENT_RUN, RUN


def create(old, project, python):
    original.RUN, original.MODULE, original.BASE_RUN = RUN, MODULE, PARENT_RUN
    spec = original.create(old, project, python)
    spec.update(replaces_run_id=OLD_RUN, parent_run_ids=[OLD_RUN, PARENT_RUN],
                display_name='导师补实验：恢复自适应 PAMF 三种子',
                description='复用已评分种子，剩余独立自适应配方继续同契约同种子的 E20 前缀。',
                authorization='2026-12-05 用户要求复用已完成实验并恢复所有缺失三种子。')
    spec['execution'].update(launch_owner='codex-adaptive-recovery-20261205',
        gpu_policy='All GPUs; at most one own worker per card, preserve parent workers; >=8500 MiB for prediction/smoke, >=16000 MiB for training, fewer than four CUDA processes',
        stop_rule='Wait for the exact parent E20; stop on failed parent, source identity, smoke, train, prediction or scorer; preserve completed artifacts')
    spec['notes'] = ['Reuse all 13 previously scored rows; do not retrain or repredict them.',
        'The 14 remaining distinct-profile continuations wait for their same-row, same-seed source-only E20.',
        'Fifteen fallback profiles and all ordinary PL results reuse the parent recovery matrix.',
        'PAMF+DURA readouts use one fixed DURA matched to each source contract in a separately registered matrix.']
    return spec


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--template', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--project', required=True)
    parser.add_argument('--python', required=True)
    args = parser.parse_args()
    spec = create(json.loads(Path(args.template).read_text(encoding='utf-8')), args.project, args.python)
    Path(args.output).write_text(json.dumps(spec, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
