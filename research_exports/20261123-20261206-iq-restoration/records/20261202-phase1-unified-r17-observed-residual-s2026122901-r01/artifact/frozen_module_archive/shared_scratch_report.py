"""Report scored scratch-fusion results and their actual source training costs."""

import argparse
import json
from pathlib import Path

from experiments.pamf_lora_main import shared_jointfailure_report as report

REGISTERED = {
    '20261129-phase1-shared-scratch-dura-realgain-s2026112963-r01': (2026112963, '无额外逐包松弛'),
    '20261129-phase1-shared-scratch-relaxed-s2026112967-r01': (2026112967, '逐包学习 MAP 松弛权重'),
}


def render(scores, proofs, candidate, output, *, latencies=None):
    if candidate not in REGISTERED or set(proofs) != {'lora', 'wisig'}:
        raise ValueError('Expected registered scratch candidate and both source training proofs')
    seed, relaxation = REGISTERED[candidate]
    for dataset, proof in proofs.items():
        if (proof.get('status') != 'SOURCE_FROZEN' or proof.get('dataset') != dataset or
                proof.get('seed') != seed or proof.get('steps') != 10000 or
                proof.get('initialization') != 'random_restorer_no_restoration_checkpoint' or
                any(proof.get(key) != 0 for key in ('TX_reads', 'V_reads', 'target_reads'))):
            raise ValueError(f'Incomplete or mismatched {dataset} source training proof')
    if latencies is not None:
        if set(latencies) != {'lora', 'wisig'}:
            raise ValueError('Both latency measurements are required')
        for dataset, value in latencies.items():
            if (value.get('dataset') != dataset or value.get('candidate') != candidate or
                    value.get('source_only') is not True or value.get('truth_read') is not False or
                    value.get('batch') != 1 or value.get('samples') != 100):
                raise ValueError(f'Invalid {dataset} latency measurement')
    lines = [
        '两数据集使用相同的时频粗恢复、信道作用估计、三次展开和相位对齐逐频实增益结构；'
        f'本版本采用{relaxation}。LoRa 输入 8192 点，WiSig 输入 256 点，分别从随机初始化独立训练权重。', '',
        '源 U 在线模拟 clean／受扰配对，固定各 10000 步末权重。LoRa 使用冻结 W24 教师，'
        'WiSig 使用冻结 Tri-SIG-TIME SSL F0 默认头；clean 教师置信度至少 0.95 时产生伪标签。'
        '损失包含恢复和 clean 教师 KL、0.2 倍伪标签交叉熵、0.2 倍恢复波形误差及 1.5 倍 clean 波形误差。'
        'U 的真实 TX、源 V 和目标 IQ／真值／统计均未用于训练或选权。', '',
        '| 数据集 | 训练秒数 | 峰值 CUDA 分配字节 | 恢复器参数 | 伪标签接受数 / 曝光数 | 时延 |',
        '| --- | ---: | ---: | ---: | ---: | --- |',
    ]
    for dataset in ('lora', 'wisig'):
        proof = proofs[dataset]
        delay = '待实测' if latencies is None else f"{latencies[dataset]['ms_mean']:.3f} ms"
        lines.append(f"| {dataset} | {proof['seconds']:.2f} | {proof['peak_cuda_bytes']} | {proof['parameters']} | "
                     f"{proof['pseudo_accepted']} / {proof['source_u_exposures']} | {delay} |")
    timing = ('端到端时延待实测。' if latencies is None else
              '时延为共享 RTX 3090 上各 10 次预热、100 次同步单包测量，包含输入转换、恢复、默认头和输出回传；'
              '不包含权重加载或信道生成。')
    lines += ['', f'权重：`runs/{candidate}/lora/model.pt` 和 `runs/{candidate}/wisig/model.pt`。'
                  f'以上训练耗时不包括教师历史训练；{timing}', '',
              '历史 LoRa Full、WiSig Main 和本任务目标筛查存在曝光；完整样本与排除本任务开发样本分开报告。'
              '目标筛查结果参与确定后续研究方向；本版权重与规则固定后按全矩阵独立评分。']
    report.render(scores, output, candidate=candidate, method_lines=lines)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('lora', 'wisig', 'lora-fit', 'wisig-fit', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--candidate', choices=tuple(REGISTERED), required=True)
    parser.add_argument('--lora-latency', type=Path)
    parser.add_argument('--wisig-latency', type=Path)
    args = parser.parse_args()
    read = lambda path: json.loads(path.read_text(encoding='utf-8'))
    if (args.lora_latency is None) != (args.wisig_latency is None):
        parser.error('Provide both latency measurements or neither')
    latency = None if args.lora_latency is None else {'lora': read(args.lora_latency), 'wisig': read(args.wisig_latency)}
    render({'lora': read(args.lora), 'wisig': read(args.wisig)},
           {'lora': read(args.lora_fit), 'wisig': read(args.wisig_fit)}, args.candidate, args.output, latencies=latency)
