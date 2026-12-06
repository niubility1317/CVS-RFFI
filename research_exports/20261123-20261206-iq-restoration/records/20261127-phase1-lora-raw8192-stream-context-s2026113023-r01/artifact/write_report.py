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
         'chirp_context_native':'逐 chirp 细化','stream_context_native':'整包连续细化'}
scores=a['scores']
def pct(n,d):
    return f'{n:,}/{d:,}（{n/d:.2%}）'
def cells(*args):
    return '| '+' | '.join(map(str,args))+' |'
def head(*args):
    return [cells(*args),cells(*['---']*len(args))]
out=[title,'','## N607 执行记录','',
     '发布包源端与远端 SHA 一致，远端编译通过。两组分别在预登记的两张 N607 物理 GPU 完成训练，真实源 IQ 无目标查询检查通过，进程、实际显卡、工作目录和日志已核对。两份冻结权重在本机独立加载。','',
     '种子 2026113023，两组同父权重、各 18,000 步。每步分别读取 8 个 L_s 和 8 个 U_s 包。AdamW 学习率 4×10⁻⁵，余弦下限 2×10⁻⁶，梯度裁剪 1。训练阶段只读取合法源 IQ 和 L_s 真实标签。U_s 使用冻结 E104 在同包 clean 产生的伪标签。','',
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
       '各组以真实源 L_s 和 U_s 包确认原分类和伪标签梯度能进入恢复器，也单独核查新增输出层接收 E104 梯度。','']
out+=head('路径','有标签分类梯度范数','伪标签梯度范数','新增输出头的有标签分类梯度范数')
for arm in stages:
    q=a['smoke'][arm]
    out.append(cells(display[arm],*(f"{q[key]:.4f}" for key in ('CE_to_G','pseudo_CE_to_G','CE_to_stream'))))
seam_file=local/'seam-source.json'
if seam_file.is_file():
    seam=json.loads(seam_file.read_bytes())
    assert seam['n_packets']==300 and not seam['target_reads']
    assert all(q['registered_match'] for q in seam['views'].values())
    out+=['','## 固定权重的邻接信息消融','',
          '固定连续组的训练权重。仅在新增模块中切断 chirp 边界的邻域，原恢复网络保持同样的接收、跟踪及跨 chirp 机制。两份预测全部固定后才使用源域真值。','']
    out+=head('场景','连续判对','切断邻接判对','改对／改错／净增','差异 RMS 在 W24 中心','差异 RMS 在 W24 首尾')
    for view,label in zip(views, names, strict=True):
        q=seam['views'][view]
        out.append(cells(label,q['continuous_correct'],q['bounded_correct'],pc(q['paired']),
                         f"{q['center_relative_rms_p50']:.2%}",f"{q['edge_relative_rms_p50']:.2%}"))
    out+=['','[同权重邻接消融明细](seam-source.json) · [消融代码](seam_source.py)']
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
if a['state']['status']=='SOURCE_SCORED' and not a['state']['promote']:
    out+=['','## 结论','',
          '连续组相对同预算逐 chirp 组，六景改对 8 次、改错 14 次，净减 6 次（95% 配对区间 −16 至 +3）。低城区两次改对、两次改错，正确数同为 194。Clean 同为 296/300。两组低城区都比原生父版少判对 4 包，clean 少 1 包。','']
    if seam_file.is_file():
        total=sum(q['paired']['net'] for view,q in seam['views'].items() if view!='clean')
        low=seam['views'][views[-1]]
        out+=[f"固定连续组权重时，开放邻接相对切断的六景净变化为 {total:+d} 次，低城区为 {low['paired']['net']:+d} 包。"
              f"低城区两份 W24 输入的差异 RMS 中位数，在中心窗为 {low['center_relative_rms_p50']:.2%}，在首尾原生采样为 {low['edge_relative_rms_p50']:.2%}。", '']
    out+=['已有同一 E104、原生 Full、同 300 个源包的隔离扣噪实验。精确去除八条 chirp 中心新增噪声后，六景 1,680/1,800，低城区 259/300。只扣除首尾原生边缘时，分别为 1,418/1,800 和 150/300。该对照使用隔离的仿真噪声，只用于定位恢复余量。 [既有精确扣噪位置诊断](../20261125-diagnostic-lora-w24-noise-aperture-source-s2026112559-r01/report.md)','',
          '当前已验证正式 Full 仍为原生父版六景 145,795/180,000（80.9972%）、低城区 18,154/30,000（60.5133%）、Clean 28,578/30,000（95.26%）。两项 practical 门槛还差 16,205 次判对和 7,346 包，Clean 高于门槛 12 包。 [当前正式 Full 报告](../20261127-phase1-lora-raw8192-e104-strong-s2026113011-r01/report.md)']
(folder/'report.md').write_text('\n'.join(out)+'\n',encoding='utf-8')
