import json
from pathlib import Path
import sys

repo=Path.cwd()
project=Path('project:')
base='20261126-phase1-lora-w24-joint-pamf-s2026112991-r01'
pl_run='20261127-phase1-lora-w24-paired-view-risk-s2026113007-r01'
run=sys.argv[1]
assert run in (base,pl_run)
is_pl=run==pl_run
artifact=project/'local_artifacts'/run
folder=repo/'automation_reports'/'CV-SincNet'/run

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

a=read(artifact/'source-summary.json')
b=read(artifact/'b1-source.json')
risk=read(artifact/'readout-source.json')
record=read(folder/'experiment.json')
assert record['code']['commit']==a['code_commit']
views=('clean','practical_high','practical_mid','practical_low_suburban','practical_high_urban','practical_mid_urban','practical_low_urban')
assert tuple(a['views'])==views
primary='hard_view_risk' if is_pl else 'joint'
reference='mean_view_risk' if is_pl else 'unet_parent'
labels=dict(direct='E104 直通',outer_half='首尾 DURA＋E104',unet_parent='原 U-Net＋E104',
            pamf_only='仅更新 PAMF',frozen_pamf_ce='仅更新恢复器，固定 E104',
            joint='联合训练，L_s 真标签',joint_g_fixed_e104='联合恢复器＋E104',
            joint_f_parent_g='原 U-Net＋联合 PAMF',fixed_e104_clean_pl='原冻结 E104 伪标签父版',
            generic_source='旧通用扰动续训（归档）',strong_source='强扰动父版',
            mean_view_risk='同包双扰动平均风险',hard_view_risk='同包双扰动难例风险')
s=a['scores']
lines=[]

def add(*text):
    lines.extend(text)

def row(*cells):
    add('| '+' | '.join(map(str,cells))+' |')

def table(*cols):
    row(*cols)
    row(*('---',)*len(cols))

def pct(n,total):
    return f'{n:,}/{total:,}（{n/total:.2%}）'

def pc(data):
    return f"{data['repairs']}/{data['harms']}/{data['net']:+d}"

def ci(key,contrast):
    q=a['intervals'].get(contrast,{}).get(key)
    return '—' if q is None else '［'+'，'.join(f'{x:.1f}' for x in q)+'］'

quote=chr(96)
add('# '+record['display_name'],'',f'- 实验 {quote}{run}{quote}，执行提交 {quote}{a["code_commit"]}{quote}。',
    '- [实验配置](experiment.json) · [状态记录](events.jsonl)',
    '- [独立双扰动风险 JSON](/'+(artifact/'readout-source.json').as_posix()+')。',
    f'- N607 源域执行已核实。控制器状态 {a["state"]["status"]}，源域预测固定后完成独立评分和复核。',
    '','## 训练','',
    '数据为 lora_full_packets_v1，划分 lora_rx5_main_v1:392005。原 E104 初始化 PAMF 骨干和默认分类头。两组共用合法源 IQ 训练 40,000 步的强扰动父权重，固定 E104。两组各续训全部恢复器参数 12,000 步，AdamW 学习率 4×10⁻⁵，余弦下限 2×10⁻⁶，梯度裁剪 1。每步有 8 个带标签 L_s 包与 8 个无标签 U_s 包。两类各 96,000 次抽样，每次生成两个独立受扰视图，两类合计 384,000 次受扰视图。',
    '',
    '沿用已冻结父版的回写结构，恢复的复 IQ 写入 8×2×432 的中心 384 点，48 个原生边缘点直传。基础损失包括受扰 L_s 恢复后交叉熵、clean L_s 交叉熵、clean E104 后验 KL、配对频谱与时域误差和 clean 恒等约束。权重依次为 1、0.65、0.30、0.30、0.25、1.50。PAMF 前向沿用部署时的归一化和 dropout 行为，始终冻结。','')
if is_pl:
    n=a['proof'][primary]['U_PL_accepted']
    add(f'冻结 E104 只看 clean U_s，保留置信度至少 0.95 的预测类别。伪标签用于同一包两次经独立模拟扰动和恢复后的交叉熵，权重为 1，以全批 U_s 数归一化。PAMF 骨干和默认头均使用冻结 E104，优化器只更新恢复器。实际接受 **{pct(n,96000)}** 次 U_s 训练曝光，包含重复抽到同一物理包的次数。','')
add('两组共享两次扰动和所有物理包，以三分之一概率使用 −8 至 +4 dB 强白噪声。对照对每包两张受扰视图的身份损失取平均。候选把同包真标签 CE 和伪标签 CE 换成 25% 均值加 75% 平滑最大值，温度为 0.25，等损失时与对照相同。较难视图的梯度权重随差距从 0.5 增至 0.875。其他损失仍按同一批 IQ 平均。','')
add('冻结记录确认，训练中读取 U_s 真实 TX、源 V、目标数据、正式 practical 视图和仿真真值的次数均为 0。',
    '','## Full 源域成绩','',
    '固定 300 个物理包，5 台源接收机各 60 个包。每景 300 次识别，实用六景 1,800 次。对照使用同包并核对直通预测。','')
table('路径','六景','低城区','Clean')
for mode,sc in s.items():
    row(labels[mode],pct(sc['six_correct'],1800),pct(sc['low_urban_correct'],300),pct(sc['by_scene']['clean'],300))
add('','各景正确数，每景分母 300。','')
table('路径','Clean','高郊','中郊','低郊','高城','中城','低城')
for mode,sc in s.items():
    row(labels[mode],*(sc['by_scene'][v] for v in views))
add('','## 同包纠错','',
    '单元格为改对数／改错数／净变化。区间按接收机分层，以物理包为单位重采样，置信水平 95%，单位为正确数。','')
table('候选 / 对照','六景','六景区间','低城区','低城区区间','Clean')
for mode in ((primary,reference) if is_pl else ('pamf_only','frozen_pamf_ce','joint','joint_g_fixed_e104','joint_f_parent_g')):
    candidates=['direct','outer_half','strong_source']+([reference] if mode!=reference else [])
    if mode=='joint' and not is_pl:
        candidates+=['pamf_only','frozen_pamf_ce','joint_g_fixed_e104','joint_f_parent_g']
    for ref in candidates:
        key=f'{mode}_vs_{ref}'
        if key in a['paired']:
            pair=a['paired'][key]
            row(labels[mode]+' / '+labels[ref],pc(pair['six']),ci('CI95_net_six',key),
                pc(pair[views[-1]]),ci('CI95_net_low',key),pc(pair['clean']))
add('','## 接收机和发射机分组','',
    f'主比较为{labels[primary]} / {labels[reference]}。每格为候选正确数／对照正确数／净变化。','')
table('分组','物理包数','六景','低城区','Clean')
rx=('b200_1','b200_mini_1','b210_1','pluto_1','rtl_1')
for dim in ('rx','tx'):
    for p,q in zip(a['groups'][primary][dim],a['groups'][reference][dim],strict=True):
        assert (p['group'],p['n'])==(q['group'],q['n'])
        group=rx[p['group']] if dim=='rx' else f"TX 类别 {p['group']}"
        row(group,p['n'],*(f'{p[k]} / {q[k]} / {p[k]-q[k]:+d}' for k in ('six_correct',views[-1],'clean')))
add('','## 独立双扰动风险检查','',
    '两组冻结后，在同一 300 个源 V 包上另生成两个独立的通用受扰视图。两组以及父版使用相同序列，固定 E104。梯度权重列根据固定难例目标公式，使用观察到的分类损失差计算，平均风险训练组实际使用均匀权重。','')
table('路径','平均 CE','较难视图 CE','绝对差','受扰视图正确数','两次均对的物理包','按难例公式的较大权重均值')
for mode,q in risk['rows'].items():
    row(labels[mode],*(f"{q[k]:.4f}" for k in ('avg_ce','hard_ce','abs_gap_mean')),
        q['n_views_correct'],q['n_both_correct'],f"{q['harder_weight_mean']:.2%}")
add('','训练日志每 50 步取样一次。首尾各 1,000 步的平均损失如下。候选 CE 按难例风险还原日志原值，两行 CE 数值的定义随分组变化。','')
table('路径','时间窗','L_s 分类损失','U_s 分类损失','L_s 同包 CE 平均差','复 IQ 均方误差')
for mode,windows in a['logged_objective'].items():
    for name,q in windows.items():
        row(labels[mode],'首 1,000 步' if name=='first_1000' else '末 1,000 步',
            *(f"{q[k]:.4f}" for k in ('labeled_CE','pseudo_CE','labeled_abs_ce_gap','complex_MSE')))
add('','## 工程成本','',
    '两组恢复器均为 308,676 参数，PAMF 507,589 参数。所有恢复器权重参与训练，E104 全部冻结。训练峰值按已分配 CUDA 显存计算。')
if b:
    add(f'B1 运行在 N607 GPU {b["physical_gpu"]}（{b["device"]}，PyTorch {b["torch"]}），使用一个源 U_s 受扰包，预热 12 次后同步计时 40 次。端到端包含原生输入构造、设备传输、恢复、默认分类头和读出。')
else:
    add('B1 实测待补。')
add('')
table('路径','新增训练时长','训练显存峰值','恢复 B1 中位／P95','端到端 B1 中位／P95')
def ms(point):
    return '—' if point is None else f"{point['median_ms']:.2f} / {point['p95_ms']:.2f} ms"
for mode in (b['observations'] if b else a['proof']):
    p=a['proof'].get(mode)
    cost=b['observations'][mode] if b else {}
    row(labels[mode],f"{p['worker_seconds']/60:.2f} 分钟" if p else '—',
        f"{p['peak_cuda_bytes']/2**30:.2f} GiB" if p else '—',ms(cost.get('g_b1')),ms(cost.get('end_to_end_b1')))
add('','## 产物与测试范围','',
    '- [独立双扰动风险 JSON](/'+(artifact/'readout-source.json').as_posix()+')。',
    f'- N607 {quote}runs/{run}{quote} 保存配置、日志、无查询 smoke、冻结权重、Full 源域预测和独立评分。',
    '- 本机 [同包复核 JSON](/'+(artifact/'source-summary.json').as_posix()+')。')
if b:
    add('- 本机 [B1 实测 JSON](/'+(artifact/'b1-source.json').as_posix()+')。')
add('- 本轮只使用 Full 视图。历史联合更新 PAMF 的行只作为源域对照。')
if is_pl:
    promotion=a['state'].get('promote') or a['state']['status']!='SOURCE_SCORED'
    add('- 固定 E104 路径的晋级条件是六景超过父版及全部对照，低城区超过平均风险对照且达到其他对照最高值，clean 至少达到直通与父版。'+
        ('已经达到源域晋级条件。' if promotion else '本轮未达到晋级条件，未启动 30,000 包预测。'))
(folder/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
