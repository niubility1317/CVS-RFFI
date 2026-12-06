
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path.cwd()))
from experiments.pamf_lora_main.shared_jointfailure_report import render
from experiments.pamf_lora_main.unified_classwise_formal import RUN

home=Path(__file__).resolve().parent
local=home/'local-score'
pred=local/'predictions'
report_root=Path('project:/automation_reports/CV-SincNet')/RUN

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

scores={'lora':read(local/'lora/scores.json'),'wisig':read(home/'wisig-independent/scores.json')}
if not all(score.get('candidate')==RUN and score.get('truth_last') is True for score in scores.values()):
    raise ValueError('Both independent scores must refer to the fixed formal candidate')
method=[
    '两数据集共享首轮 MAP 修正、DURA 信道作用估计与正实增益恢复。LoRa 输入和输出为 8,192 点复数 IQ。WiSig 输入和输出为 256 点双通道 IQ。分别拟合 4,800 步，固定末步。识别器和原默认头位于恢复网络外。',
    '',
    '权重从各自合法的冻结 R02、R07、R17、原生实增益父分支初始化。新增训练只更新首轮 MAP 中的先验副本和逐频实增益校正。LoRa 与 WiSig 分别使用 4,096 和 12,000 个合法源 U 包、批量 4 和 16。两侧各用同包两份独立模拟，并使用冻结的 W24 E104 或 Tri-SIG-TIME SSL F0 生成干净源包高置信伪标签。训练目标包含困难包伪标签纠错、已判对及干净包保持、波形损失、双视图配对蒸馏和类别加权 KL。两侧源 U 真实 TX、源 V、目标数据和正式评分均未用于拟合。',
    '',
    '历史 Full 和 Main 曾曝光。报告同时列全量以及剔除预登记开发包后的子集。LoRa 可用的 DURA 对照为同合同 R69 适配版。固定 WiSig DURA v1.0 权重的 256 点结构在 LoRa 的 8,192 点合同下缺少原版匹配项。',
    '',
    '| 数据集 | 训练秒数 | 峰值 CUDA 分配字节 | 教师前向样本次（拟合＋诊断） | 恢复参数／新增训练参数 | B1 p50／p95 |',
    '| --- | ---: | ---: | ---: | ---: | ---: |',
]
probes=[]
for dataset in ('lora','wisig'):
    fit=read(pred/'source'/dataset/'fit.json')
    if fit['run_id']!=RUN or fit['steps']!=4800 or fit['target_reads']!=0 or fit['TX_reads']!=0 or fit['V_reads']!=0:
        raise ValueError(f'Wrong training proof for {dataset}')
    b1=read(pred/(dataset+'-b1.json'))
    name='LoRa' if dataset=='lora' else 'WiSig'
    method.append(f'| {name} | {fit["seconds"]:.2f} | {fit["peak_cuda_bytes"]} | '
                  f'{fit["teacher_forward_samples"]}+{fit["source_probe_teacher_forward_samples"]} | '
                  f'{fit["restore_parameters"]}／{fit["params"]} | {b1["median_ms"]:.3f}／{b1["p95_ms"]:.3f} ms |')
    probe=read(pred/(dataset+'-source-probe.json'))
    if probe['used_for_selection'] or [row['step'] for row in probe['history']]!=[1200,2400,3600,4800]:
        raise ValueError(f'Wrong fixed diagnostic for {dataset}')
    for row in probe['history']:
        quiet,burst=row['clean'],row['impaired']
        probes.append(f'| {name} | {row["step"]} | {quiet["correct"]}／{quiet["accepted"]} | '
                      f'{burst["correct"]}／{burst["accepted"]} | {burst["repairs"]} | {burst["harms"]} |')
    weights=(pred/'source'/dataset/'gain.pt').as_posix()
    method_weight=f'[{name} 冻结权重]({weights})'
    if dataset=='lora':
        weight_links=[method_weight]
    else:
        weight_links.append(method_weight)
method.extend(['',
    'B1 为冻结恢复和原默认头的一次识别。从 8 次预热后的 20 次 CUDA 同步计时计算，输入预先送入 GPU。',
    '',
    ' · '.join(weight_links),
    '',
    '源域诊断使用每侧 256 个与训练互斥的固定 U 包。以下是对高置信源伪标签的符合情况，以及相对冻结锚点的改对与改错。正式矩阵只使用末步权重。原 1,200 步版当前仅有开发面板分数，预算变化的全量净效应尚缺同包正式对照。',
    '',
    '| 数据集 | 步数 | 干净符合数／接受数 | 受扰符合数／接受数 | 受扰改对 | 受扰改错 |',
    '| --- | ---: | ---: | ---: | ---: | ---: |',
    *probes,
])
output=report_root/'formal'
render(scores,output,candidate=RUN,method_lines=method)
print(output/'report.md')
