"""Report the valid LoRa row while its WiSig teacher provenance is unresolved."""
import argparse
import json
from pathlib import Path

from experiments.pamf_lora_main import shared_jointfailure_report as report
from experiments.pamf_lora_main.shared_distilled_train import RUN, SEED, STEPS


def render(score, proof, output, *, latency=None):
    if (proof.get('status') != 'SOURCE_FROZEN' or proof.get('dataset') != 'lora' or
            (proof.get('seed'), proof.get('steps'), proof.get('batch')) != (SEED, STEPS, 2) or
            proof.get('source_u_exposures') != STEPS*2 or
            proof.get('architecture') != 'ScratchRelaxedDuraRealGain' or
            proof.get('restoration_teacher') != 'LoRa native real gain' or
            proof.get('initialization') != 'random_restorer_no_restoration_checkpoint' or
            any(proof.get(key) != 0 for key in ('TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Incomplete or mismatched LoRa source training proof')
    if latency is not None and (latency.get('dataset') != 'lora' or latency.get('candidate') != RUN or
            latency.get('source_only') is not True or latency.get('truth_read') is not False or
            latency.get('batch') != 1 or latency.get('samples') != 100):
        raise ValueError('Invalid LoRa latency measurement')
    delay = '待实测' if latency is None else f"{latency['ms_mean']:.3f} ms"
    lines = [
        'LoRa 8192 点共同结构包含粗恢复、信道作用估计、三个展开先验、相位对齐逐频实增益和逐包松弛 MAP；'
        '从随机初始化训练全部恢复器参数，部署时教师不参与推理。', '',
        '使用合法源 U 通用扰动／clean 配对，冻结 W24 E104/default head 和原生实增益波形教师指导；'
        'clean 置信度至少 0.95 时生成伪标签。损失包含识别 KL、伪标签交叉熵、波形教师拟合、'
        '间隔约束及 clean 保持。未读取 U 真 TX、源 V 或目标进行训练或权重选择。', '',
        '| 步数 | Batch | 源 U 曝光 | 伪标签接受 | 间隔接受 | 训练秒数 | 峰值 CUDA 字节 | 恢复参数 | B1 平均时延 |',
        '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |',
        f"| {proof['steps']} | {proof['batch']} | {proof['source_u_exposures']} | {proof['pseudo_accepted']} | "
        f"{proof['margin_accepted']} | {proof['seconds']:.2f} | {proof['peak_cuda_bytes']} | {proof['parameters']} | {delay} |", '',
        f'LoRa 权重 `runs/{RUN}/lora/model.pt`。教师历史成本及来源见 '
        '`docs/goals/SHARED_FUSION_TEACHER_LINEAGE_20261130.md`；时延为共享 GPU 上源 U 批量 1 恢复加默认头，'
        '含输入转换和输出回传，不含权重载入及信道生成。', '',
        '对应 WiSig 行所用 DURA v1 训练教师资格为 CHECKPOINT_PROVENANCE_UNVERIFIED，WiSig 自动评分已停止；'
        '本报告仅评价 LoRa，不能据此宣布双数据集目标达成。历史 Full 和开发样本已曝光，按该背景解释。', ''
    ]
    report.render({'lora': score}, output, candidate=RUN, method_lines=lines, allow_lora_only=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('lora', 'lora-fit', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--lora-latency', type=Path)
    args = parser.parse_args()
    read = lambda path: json.loads(path.read_text(encoding='utf-8'))
    render(read(args.lora), read(args.lora_fit), args.output,
           latency=None if args.lora_latency is None else read(args.lora_latency))
