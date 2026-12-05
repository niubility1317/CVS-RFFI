"""Register the immutable replacement of the interrupted advisor matrix."""
import argparse
import json
from pathlib import Path

from . import three_seed_matrix_register as original
from .recovery import MODULE, PARENT_RUN, RUN


def create(old, project, python):
    original.RUN, original.MODULE = RUN, MODULE
    spec = original.create(old, project, python)
    spec.update(replaces_run_id=PARENT_RUN,
                parent_run_ids=[PARENT_RUN, *spec['parent_run_ids']],
                display_name='导师补实验：复用已完成成果并恢复缺失的三种子',
                description='原 24 设置 PAMF、普通 PL 与 STAR B 三种子矩阵；复用已完成评分、预测、冻结识别器及同契约 E20 前缀。',
                authorization='2026-12-05 用户要求已完成实验不重跑，恢复缺失的三种子并按数据契约匹配 DURA。')
    spec['execution'].update(launch_owner='codex-advisor-recovery-20261205',
        gpu_policy='All eight GPUs eligible; one own worker per GPU, fewer than four total CUDA processes; >=8500 MiB free for prediction/smoke and >=16000 MiB for training',
        stop_rule='Stop dispatch on source identity, no-query smoke, training, prediction or independent scoring technical failure; preserve all other owners and prior artifacts')
    spec['checkpoint']['sources'].append('Same-row complete source checkpoints and the same-seed same-contract frozen E20 prefix from the interrupted parent run')
    spec['notes'] = [
        'The original 216-row matrix remains fixed; completed parent scores, predictions and checkpoints are reused without re-execution.',
        'The interrupted same-row source E20 prefix is retained and only the missing fixed E21-E50 segments are trained.',
        'Raw, clean, six practical and three weak-LEO predictions are truth-blind; the scorer runs independently after each complete row.',
        'PAMF+DURA readouts use one matching fixed DURA per source contract in a separately registered dependent matrix.',
    ]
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
