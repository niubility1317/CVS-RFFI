import json
from pathlib import Path
import sys

import numpy as np


run = sys.argv[1]
local = Path('project:/local_artifacts') / run
report = Path('automation_reports/CV-SincNet') / run / 'report.md'
baseline = '20261127-phase1-lora-raw8192-e104-strong-s2026113011-r01'
old = json.loads((local.parent/baseline/'source-summary.json').read_bytes())
proof = json.loads((local/'source-predictions.json').read_bytes())
score = json.loads((local/'source-scores.json').read_bytes())
detail = json.loads((local/'paired-details.json').read_bytes())
smoke = json.loads((local/'smoke.json').read_bytes())
verify = json.loads((local/'state.json').read_bytes())
rt = json.loads((local/'release'/'submit.json').read_bytes())
assert verify['status'] == 'SOURCE_SCORED' and smoke['status'] == 'PASS'
assert score['status'] == 'ANALYZED' and score['source_truth_last'] and not score['target_reads']
assert proof['status'] == 'PREDICTIONS_FROZEN' and not proof['source_truth_reads'] and not proof['target_reads']
assert proof['waveform']['diagnostics_only'] and proof['waveform']['direct_and_parent_parity']
assert len(proof['physical_ids'])==len(set(proof['physical_ids']))==score['n_packets']==300
assert score['n_practical']==1800 and len(proof['views'])==7
for mode in ('direct','raw_e104_strong'):
    assert old['scores'][mode]['by_scene']==score['scores'][mode]['by_scene']
with np.load(local/'predictions.npz',allow_pickle=False) as file:
    assert list(file)==proof['views'] and all(file[v].shape==(6,300) for v in file)

labels = dict(direct='E104 直通', raw_e104_strong='原生冻结父版', learned_best_gain='原学习方向，最小二乘幅度',
              noise_same_dose='同中心窗幅度，精确扣噪方向', noise_exact='完整精确扣噪',
              noise_exact_keep_orthogonal='完整扣噪，再加学习修正的正交分量')


def row(*items):
    return '| '+' | '.join(map(str,items))+' |'


def header(*items):
    return [row(*items),row(*['---']*len(items))]


def pct(n,d):
    return f'{n:,}/{d:,}（{n/d:.2%}）'


def interval(values):
    return '［'+'，'.join(f'{x:.2f}'.rstrip('0').rstrip('.') for x in values)+'］'


def paired(values):
    return f"{values['repairs']}/{values['harms']}/{values['net']:+d}"


title = report.read_text(encoding='utf-8').split('## N607 执行证据')[0].rstrip()
out = [title,'','## N607 执行证据','',
       '发布包 SHA 比对与远端编译通过。GPU 7 以原生父版和 E104 真权重完成无目标查询检查，七景直通、冻结父版逐包预测复现原有结果。全部预测固定后，独立 CPU 评分完成。0 次训练、0 次目标访问。','',
       '## 源域七景正确数','']
out += header('处理', 'Clean','高郊区','中郊区','低郊区','高城区','中城区','低城区','六景','低城区准确率')
views = proof['views']
for mode in proof['modes']:
    s = score['scores'][mode]
    out.append(row(labels[mode], *(s['by_scene'][v] for v in views), pct(s['six_correct'],1800),pct(s['low_urban_correct'],300)))

out += ['','## 配对改对与改错','',
        '每格为改对／改错／净增。95% 区间按同一物理包在源接收机内配对重采样。','']
out += header('对照','六景','六景区间','低城区','低城区区间','Clean')
for k, q in score['paired_contrasts'].items():
    x, y = k.split('_vs_')
    p = detail['paired'][k]
    out.append(row(f'{labels[x]} / {labels[y]}',paired(p['six']),interval(q['CI95_net_six']),
                   paired(p[views[-1]]),interval(q['CI95_net_low']),paired(p['clean'])))
out += ['','## 同幅度方向更换的分组效果','']
out += header('分组','物理包数','六景改对／改错／净增','低城区改对／改错／净增')
group = detail['groups']['noise_same_dose_vs_raw_e104_strong']
rx = ('b200_1','b200_mini_1','b210_1','pluto_1','rtl_1')
for axis in ('rx','tx'):
    for g in group[axis]:
        name = rx[g['group']] if axis=='rx' else f"W24 发射机类别 {g['group']}"
        out.append(row(name,g['n'],paired(g['six']),paired(g['low'])))

out += ['','## 低城区的实际修正','',
        '以下度量均使用 W24 中心线性读出。匹配同幅度时，原生边缘的修正幅度可随方向一起改变。两种处理最后都经原 W24 归一化。','']
out += header('度量','P10','中位数','P90')
names = dict(learned_dose='父版修正 RMS／实收 RMS', exact_dose='精确噪声 RMS／实收 RMS',
             same_dose_exact_fraction='父版修正 RMS／精确噪声 RMS', direction_cosine='修正与扣噪方向的余弦',
             learned_best_nonnegative_gain='学习方向的最小二乘幅度系数', actual_parallel_fraction='父版沿扣噪方向分量／精确噪声',
             learned_remaining='父版残差 RMS／精确噪声 RMS', gain_only_remaining='幅度优化后残差 RMS／精确噪声 RMS')
low = score['waveform']['dose_by_scene'][views[-1]]
for name, label in names.items():
    out.append(row(label,*(f'{x:.4f}' for x in low[name]['p10_p50_p90'])))
out += ['',f"低城区有 {low['same_dose_over_exact_count']}/300 包的学习修正 RMS 已大于精确噪声。"
           f"同幅度组中心窗 RMS 匹配误差的最大绝对值为 {low['dose_match_error']['maximum']:.2e}。",'',
        '## 结论','',
        '同样的中心窗修正幅度下，换成精确扣噪方向，六景净增 132 次，低城区净增 33 包。继续把正确方向的修正量增至完整扣噪，六景再净增 71 次，低城区再净增 39 包。方向和幅度均有恢复余量。','',
        '保留学习方向、仅用精确噪声求中心残差最小的非负幅度，残差 RMS 中位数从 44.21% 降至 41.29%，但六景少判对 32 次，低城区少 11 包。完整扣噪后加回学习修正的正交分量，低城区从 270 降到 173。这一反事实说明该分量会干扰已去除噪声的观测。它可能含信道恢复量或多余的波形修改，当前诊断未对这些构成再分解。','',
        '四个反事实依赖隔离的仿真源噪声。所有数值均限于 300 个源包。当前最好正式 Full 仍为六景 145,795/180,000、低城区 18,154/30,000、Clean 28,578/30,000。 [正式 Full 结果](../'+baseline+'/report.md)','',
        '- [源域独立评分、配对区间与剂量分位数](source-scores.json) · [配对和源分组明细](paired-details.json)',
        '- [固定恢复器权重](/'+(local.parent/baseline/'frozen/raw_e104_strong/model.pt').as_posix()+') · [盲预测与日志](/'+local.as_posix()+')']
assert rt['archive_transfer']=='VERIFIED' and rt['remote_compile']=='PASS'
report.write_text('\n'.join(out)+'\n',encoding='utf-8')
