"""Report independently scored extended training and measured resources."""
import argparse
import json
from pathlib import Path

from experiments.pamf_lora_main import shared_jointfailure_report as report
from experiments.pamf_lora_main.shared_extended_train import BATCH, RUN, SEED, STEPS


def render(scores, proofs, output, *, latencies=None, method_detail=None, weight_runs=None):
    if set(proofs) != {'lora', 'wisig'}:
        raise ValueError('Both source training proofs required')
    for dataset, proof in proofs.items():
        if (proof.get('status') != 'SOURCE_FROZEN' or proof.get('dataset') != dataset or
                (proof.get('seed'), proof.get('steps'), proof.get('batch')) != (SEED, STEPS, BATCH[dataset]) or
                proof.get('source_u_exposures') != STEPS * BATCH[dataset] or
                proof.get('initialization') != 'random_restorer_no_restoration_checkpoint' or
                any(proof.get(key) != 0 for key in ('TX_reads', 'V_reads', 'target_reads'))):
            raise ValueError(f'Incomplete or mismatched {dataset} source training proof')
    if latencies is not None:
        if set(latencies) != {'lora', 'wisig'}:
            raise ValueError('Both latency measurements required')
        for dataset, value in latencies.items():
            if (value.get('dataset') != dataset or value.get('candidate') != RUN or
                    value.get('source_only') is not True or value.get('truth_read') is not False or
                    value.get('batch') != 1 or value.get('samples') != 100):
                raise ValueError(f'Invalid {dataset} latency measurement')
    lines = [
        '两数据集共享粗恢复、信道作用估计、三个展开先验、相位对齐逐频实增益与逐包松弛 MAP 求解；'
        'LoRa 为 8192 点，WiSig 为 256 点，分别从随机初始化训练全部恢复参数。', '',
    ]
    if method_detail:
        lines += [method_detail, '']
    lines += [
        '合法源 U 通用扰动／clean 同包训练；冻结识别器与各数据集原恢复教师共同指导，教师只在训练时使用。'
        'clean 识别器置信度至少 0.95 时生成伪标签；分类间隔约束仅用于恢复教师与伪标签一致的包。'
        '损失包含 clean 与恢复教师识别 KL、伪标签交叉熵、波形教师拟合、分类间隔及 clean 保持。'
        '未使用 U 真 TX、源 V 或目标信息训练或选择权重。', '',
        '| 数据集 | 识别教师 | 恢复教师 | 步数 | Batch | 训练秒数 | 峰值 CUDA 字节 | 恢复参数 | 伪标签接受 / 曝光 | 间隔接受 / 曝光 | B1 时延 |',
        '| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
    ]
    for dataset in ('lora', 'wisig'):
        p = proofs[dataset]
        delay = '待实测' if latencies is None else f"{latencies[dataset]['ms_mean']:.3f} ms"
        lines.append(f"| {dataset} | {p['teacher']} | {p['restoration_teacher']} | {p['steps']} | {p['batch']} | "
                     f"{p['seconds']:.2f} | {p['peak_cuda_bytes']} | {p['parameters']} | "
                     f"{p['pseudo_accepted']} / {p['source_u_exposures']} | "
                     f"{p['margin_accepted']} / {p['source_u_exposures']} | {delay} |")
    weights = {'lora': RUN, 'wisig': RUN} if weight_runs is None else weight_runs
    if set(weights) != {'lora', 'wisig'}:
        raise ValueError('Both dataset weight runs required')
    timing = ('时延待实测。' if latencies is None else
              '时延为共享 GPU 上同步批量 1 恢复加默认头，含输入转换及输出回传，不含 checkpoint 载入与信道生成。')
    lines += ['', f"权重：LoRa `runs/{weights['lora']}/lora/model.pt`；WiSig `runs/{weights['wisig']}/wisig/model.pt`。"
              '训练耗时不含两类教师的历史训练成本。', '',
              '教师来源、已有标签和伪标签知识及可核实的历史预算见 '
              '`docs/goals/SHARED_FUSION_TEACHER_LINEAGE_20261130.md`；未核全的上游耗时保持未知。', '',
              '目标历史 Full、此前筛查和正式成绩在定义本候选前已曝光；完整样本和排除本任务部分开发包另列，'
              '均须结合该曝光背景解读。' + timing, '']
    report.render(scores, output, candidate=RUN, method_lines=lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('lora', 'wisig', 'lora-fit', 'wisig-fit', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--lora-latency', type=Path)
    parser.add_argument('--wisig-latency', type=Path)
    args = parser.parse_args()
    read = lambda path: json.loads(path.read_text(encoding='utf-8'))
    if (args.lora_latency is None) != (args.wisig_latency is None):
        parser.error('Provide both latency measurements or neither')
    measured = None if args.lora_latency is None else {'lora': read(args.lora_latency), 'wisig': read(args.wisig_latency)}
    render({'lora': read(args.lora), 'wisig': read(args.wisig)},
           {'lora': read(args.lora_fit), 'wisig': read(args.wisig_fit)}, args.output, latencies=measured)
