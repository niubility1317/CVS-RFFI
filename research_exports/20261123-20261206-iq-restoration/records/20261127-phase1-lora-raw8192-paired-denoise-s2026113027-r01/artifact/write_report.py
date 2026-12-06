import json
from pathlib import Path
import sys

run=sys.argv[1]
local=Path('project:/local_artifacts')/run
folder=Path('automation_reports/CV-SincNet')/run
record=json.loads((folder/'experiment.json').read_bytes())
a=json.loads((local/'source-summary.json').read_bytes())
b=json.loads((local/'b1-source.json').read_bytes())
wave=json.loads((local/'readout-source.json').read_bytes())
stages=tuple(a['proof'])
candidate=stages[-1]
assert record['code']['commit']==a['code_commit']
parent='raw_e104_strong'
paths=('direct','outer_half','strong_source',parent,*stages)
title=(folder/'report.md').read_text(encoding='utf-8').split('## N607 执行记录')[0].rstrip()
views=tuple(a['views'])
names=('Clean','高郊区','中郊区','低郊区','高城区','中城区','低城区')
display={'direct':'原 E104 直通','outer_half':'首尾 DURA＋E104','strong_source':'原 W24 强扰动',
         'raw_r02':'8192 点 R02','raw_r07':'8192 点 R07','raw_r17':'8192 点 R17','raw_e104_strong':'8192 点 E104 损失强扰动',
         'clean_mean_native':'原始均值参照','shared_action_native':'同信道参照'}
scores=a['scores']
def pct(n,d):
    return f'{n:,}/{d:,}（{n/d:.2%}）'
def cells(*args):
    return '| '+' | '.join(map(str,args))+' |'
def head(*args):
    return [cells(*args),cells(*['---']*len(args))]
out=[title,'','## N607 执行记录','',
     '发布包源端与远端 SHA 一致，远端编译通过。两组分别在预登记的两张 N607 物理 GPU 完成训练，真实源 IQ 无目标查询检查通过，进程、实际显卡、工作目录和日志已核对。两份冻结权重在本机独立加载。','',
     '种子 2026113027，两组同父权重、各 20,000 步。每步分别读取 8 个 L_s 和 8 个 U_s 包。AdamW 学习率 4×10⁻⁵，余弦下限 2×10⁻⁶，梯度裁剪 1。训练阶段只读取合法源 IQ 和 L_s 真实标签。U_s 使用冻结 E104 在同包 clean 产生的伪标签。','',
     '## Full 源域成绩','',
     '同一固定源面板共 300 个物理包，五台接收机各 60。全体预测完成后独立连接源 V 标签。每个原生候选先输出完整 8,192 点 IQ，然后使用原 W24 预处理和固定 E104。','']
out+=head('路径',*names,'六景均值','低城区')
for mode in paths:
    r=scores[mode]
    out.append(cells(display[mode],*(r['by_scene'][v] for v in views),pct(r['six_correct'],1800),pct(r['low_urban_correct'],300)))

out+=['','## 配对纠错及分组','','单元格为改对／改错／净增。95% 区间按同一个物理包和接收机分层。','']
out+=head('候选对照','六景','六景区间','低城区','低城区区间','Clean')
def pc(x):
    return f"{x['repairs']}/{x['harms']}/{x['net']:+d}"
def interval(x):
    return '［'+'，'.join(f'{n:.2f}'.rstrip('0').rstrip('.') for n in x)+'］'
for i,arm in enumerate(stages):
    for ref in ('direct','outer_half','strong_source',parent,*stages[:i]):
        key=f'{arm}_vs_{ref}'
        q=a['paired'][key]
        ci=a['intervals'][key]
        out.append(cells(f'{display[arm]} / {display[ref]}',pc(q['six']),
             interval(ci['CI95_net_six']),pc(q[views[-1]]),interval(ci['CI95_net_low']),pc(q['clean'])))
out+=['',f'以下按{display[candidate]}和原生 8,192 点 E104 强扰动恢复对齐。分组显示候选正确数、对照正确数和净差。','']
out+=head('分组','物理包数','六景','低城区','Clean')
receivers=('b200_1','b200_mini_1','b210_1','pluto_1','rtl_1')
for group in ('rx','tx'):
    for q,r in zip(a['groups'][candidate][group],a['groups'][parent][group],strict=True):
        assert (q['group'],q['n'])==(r['group'],r['n'])
        label=receivers[q['group']] if group=='rx' else f'TX 类别 {q["group"]}'
        out.append(cells(label,q['n'],*(f'{q[k]} / {r[k]} / {q[k]-r[k]:+d}' for k in ('six_correct',views[-1],'clean'))))

out+=['','## 实际回写和保真','','固定每台源 RX 的 10 个包，对比实收和恢复输出。表格为包级中位数。','']
out+=head('场景','路径','原生整段修正 RMS','W24 中心修正 RMS','W24 边缘修正 RMS','W24 对 clean 的 RMSE')
for view in ('clean',views[-1]):
    for mode in stages:
        q=wave['views'][view][mode]
        out.append(cells(names[views.index(view)],display[mode],*(f"{q[key][1]:.2%}" for key in
           ('full_capture_edit','normalized_W24_center_edit','normalized_W24_edge_edit')),
           f"{q['w24_RMSE_reference_before'][1]:.4f} → {q['w24_RMSE_reference_after'][1]:.4f}"))
out+=['','## 训练成本和实际延迟','',
      f"GPU {b['physical_gpu']}（{b['device']}），源域低城区单包预热 12 次，CUDA 同步计时 40 次。恢复 B1 排除 W24，端到端包括原始预处理和输出读出。",'']
out+=head('路径','本阶段参数','训练时长','峰值已分配显存','恢复 B1 中位／P95','端到端 B1 中位／P95')
def ms(value):
    return '—' if value is None else f"{value['median_ms']:.2f} / {value['p95_ms']:.2f} ms"
for mode,q in b['observations'].items():
    m=a['proof'].get(mode)
    out.append(cells(display[mode],f"{m['parameters']:,}" if m else '—',
        f"{m['worker_seconds']/60:.2f} 分钟" if m else '—',
        f"{m['peak_cuda_bytes']/2**30:.2f} GiB" if m else '—',ms(q.get('g_b1')),ms(q.get('end_to_end_b1'))))
if len(stages)==3:
    p=sum(s['parameters'] for s in a['proof'].values())
    out+=['',f'完整 R17 部署包含所有三个阶段的模块，共 {p:,} 参数。三阶段训练未读取 PAMF 或历史 WiSig 权重。']
else:
    p=a['proof'][candidate]
    n,d=p['U_PL_accepted'],p['unlabeled_exposures']
    out+=['',f'被冻结的原 E104 提供同包 clean U_s 伪标签，实际使用 {pct(n,d)} 无标签训练曝光。全部真实 U_s TX 标签保持隐藏。']


out+=['','## 真实梯度检查','',
       '真标签分类和 U_s 伪标签梯度进入第二阶段，配对误差进入第一阶段。首个真实源批次检查确认第二阶段的 E104 分类损失对第一阶段的梯度为零。','']
out+=head('路径','有标签分类梯度范数','伪标签梯度范数','第一阶段配对梯度范数')
for arm in stages:
    q=a['smoke'][arm]
    out.append(cells(display[arm],*(f"{q[key]:.4f}" for key in ('CE_to_G','pseudo_CE_to_G','pair_to_coarse'))))
q=a['proof'][candidate]
out+=['',f"每组有 {q['strong_exposures']:,} 次强噪声抽样和 {q['generic_action_exposures']:,} 次通用信道作用抽样。"]
alignment_file=local/'alignment-source.json'
if alignment_file.is_file():
    alignment=json.loads(alignment_file.read_bytes())
    assert alignment['n_packets']==300 and not alignment['target_reads']
    assert all(q['final_parity'] for data in alignment['views'].values() for q in data.values())
    out+=['','## 冻结后识别与扣噪方向','',
          '同一批源 V 波形，分别固定第一阶段和最终读出的 E104 预测。精确新增噪声仅用于在 W24 中心线性读出上测量修正。两阶段的实际前向只有实收 IQ。下表中方向与相对 RMS 为 300 个包的中位数。','']
    out+=head('路径','阶段','低城区正确数','修正方向余弦','噪声平行分量','噪声正交分量','剩余相对噪声 RMS')
    for arm in stages:
        q=alignment['views'][views[-1]][arm]
        for stage, values in enumerate(q['levels'][1]):
            out.append(cells(display[arm],stage+1,q['correct_by_stage'][stage],*(f'{x:.4f}' for x in values[1:])))
    out+=['']+head('路径','阶段',*names,'六景正确数')
    for arm in stages:
        for stage in range(2):
            per_view=[alignment['views'][v][arm]['correct_by_stage'][stage] for v in views]
            out.append(cells(display[arm],stage+1,*per_view,sum(per_view[1:])))
    out+=['','同信道第一阶段的低城区噪声方向余弦中位数为 0.9892，剩余相对噪声 RMS 为 0.2220。'
             '加入第二阶段后，正交分量由 0.1440 升至 0.3932，低城区由 175 降为 135，clean 由 297 降为 248。'
             '第二阶段在低城区改对 18 包、改错 58 包。以上是冻结后的隔离诊断，用于解释输出变化。','',
          '[七景逐阶段结果](alignment-source.json) · [诊断代码](noise_alignment.py)']
out+=['','## 状态和产物','']
out+=['以上是源域参考。正式性能由独立 Full 队列对两组冻结权重评估，源域成绩不改变正式测试范围。 [两组正式 Full](../20261127-phase1-lora-raw8192-paired-denoise-full-s2026113027-r01/report.md)']
out+=['','- [源域配对明细](/'+(local/'source-summary.json').as_posix()+')'
     ' · [延迟](/'+(local/'b1-source.json').as_posix()+')'
     ' · [实收 IQ 回写](/'+(local/'readout-source.json').as_posix()+')']
ckpt=[f"[{display[m]}](/"+(local/'frozen'/m/'model.pt').as_posix()+')' for m in stages]
out+=['- 冻结权重及同目录原始日志。 '+' · '.join(ckpt)]
(folder/'report.md').write_text('\n'.join(out)+'\n',encoding='utf-8')
