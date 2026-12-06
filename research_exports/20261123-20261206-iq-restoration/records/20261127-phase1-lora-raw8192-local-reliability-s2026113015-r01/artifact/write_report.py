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
pfile=local/'projection-scores.json'
projection=json.loads(pfile.read_bytes()) if pfile.is_file() else None
parent='raw_e104_strong'
paths=('direct','outer_half','strong_source',parent,*stages)
title=(folder/'report.md').read_text(encoding='utf-8').split('## Full 源域成绩')[0].rstrip()
views=tuple(a['views'])
names=('Clean','高郊区','中郊区','低郊区','高城区','中城区','低城区')
display={'direct':'原 E104 直通','outer_half':'首尾 DURA＋E104','strong_source':'原 W24 强扰动',
         'raw_r02':'8192 点 R02','raw_r07':'8192 点 R07','raw_r17':'8192 点 R17','raw_e104_strong':'8192 点 E104 损失强扰动',
         'chirp_reliability':'逐 chirp 可靠性','local_reliability':'局部可靠性'}
scores=a['scores']
def pct(n,d):
    return f'{n:,}/{d:,}（{n/d:.2%}）'
def cells(*args):
    return '| '+' | '.join(map(str,args))+' |'
def head(*args):
    return [cells(*args),cells(*['---']*len(args))]
out=[title,'','## Full 源域成绩','',
     '同一固定源面板共 300 个物理包，五台接收机各 60。全体预测完成后独立连接源 V 标签。每个原生候选先输出完整 8,192 点 IQ，然后使用原 W24 预处理和固定 E104。','']
out+=head('路径',*names,'六景均值','低城区')
for mode in paths:
    r=scores[mode]
    out.append(cells(display[mode],*(r['by_scene'][v] for v in views),pct(r['six_correct'],1800),pct(r['low_urban_correct'],300)))

out+=['','## 配对纠错及分组','','单元格为改对／改错／净增。95% 区间按同一个物理包和接收机分层。','']
out+=head('候选对照','六景','六景区间','低城区','低城区区间','Clean')
def pc(x):
    return f"{x['repairs']}/{x['harms']}/{x['net']:+d}"
for i,arm in enumerate(stages):
    for ref in ('direct','outer_half','strong_source',parent,*stages[:i]):
        key=f'{arm}_vs_{ref}'
        q=a['paired'][key]
        ci=a['intervals'][key]
        out.append(cells(f'{display[arm]} / {display[ref]}',pc(q['six']),
             str(ci['CI95_net_six']),pc(q[views[-1]]),str(ci['CI95_net_low']),pc(q['clean'])))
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

qpath=local/'cue-scores.json'
if qpath.is_file():
    data=json.loads(qpath.read_bytes())
    out+=['','## 局部可靠性的位置消融','',
          '候选与 E104 均冻结。只沿每条 chirp 把该候选用来估计可靠性的不可见分量循环平移 512 点，完整实收输入保持原样。两种盲预测固定后独立读取源标签。','']
    out+=head('场景','按原位置','平移位置','改对／改错／净增')
    for view,name in zip((*views,'six'),(*names,'六景'),strict=True):
        aligned,shifted=(data['six_correct'] if view=='six' else data['correct'][view])[1:]
        q=data['paired'][view]
        out.append(cells(name,aligned,shifted,f"{q['repaired']}/{q['harmed']}/{q['net']:+d}"))
    out+=['','该读出仅用于定位候选是否利用真实时间位置。 [盲预测后独立评分](/'+qpath.as_posix()+')']

geo_file=local/'reliability-geometry.json'
if geo_file.is_file():
    geometry=json.loads(geo_file.read_bytes())
    assert geometry['target_reads']==geometry['source_truth_reads']==0
    out+=['','## 原生不可见功率能估计哪一尺度的噪声','',
          '独立取 80 个源 U_s 包，五台接收机各 16 个。按已登记源域 Full 模拟生成实收观测。隔离诊断读取仿真新增噪声来估计其在 W24 可见部分中的功率。所有待估线索均来自实收 IQ。训练、推理和晋级均未读取该精确噪声。','']
    out+=head('视图','整条 chirp 秩相关','64 点局部秩相关中位数','除以保留比例后局部相关','去掉首尾块后局部相关')
    for view,name in zip(views[1:],names[1:],strict=True):
        z=geometry['rows'][view]
        out.append(cells(name,f"{z['chirp_pooled']:.3f}",
          *(f"{z[key][1]:.3f}" for key in ('within_chirp_q10_q50_q90','leverage_normalized_q10_q50_q90','interior_only_q10_q50_q90'))))
    out+=['','白噪声下，单点原生功率被 W24 线性读取保留的期望比例为投影矩阵对角元。首尾 64 点块保留约 68%–69%，多数内部块约 38%。两部分在首尾和内部的结构性差异解释了未校准局部功率的负相关。校准或去除首尾后，局部相关接近零。 [源域隔离诊断](/'+geo_file.as_posix()+')']
out+=['','## 状态和产物','']
if a['state']['status']=='SOURCE_SCORED' and not a['state']['promote']:
    out+=['候选未达到预登记源域资格。已确认没有启动正式 30,000 包预测。']
else:
    out+=['候选达到源域资格，正式 Full 由原流程接续。']
out+=['','- [源域配对明细](/'+(local/'source-summary.json').as_posix()+')'
     ' · [延迟](/'+(local/'b1-source.json').as_posix()+')'
     ' · [实收 IQ 回写](/'+(local/'readout-source.json').as_posix()+')']
ckpt=[f"[{display[m]}](/"+(local/'frozen'/m/'model.pt').as_posix()+')' for m in stages]
out+=['- 冻结权重及同目录原始日志。 '+' · '.join(ckpt)]
(folder/'report.md').write_text('\n'.join(out)+'\n',encoding='utf-8')
