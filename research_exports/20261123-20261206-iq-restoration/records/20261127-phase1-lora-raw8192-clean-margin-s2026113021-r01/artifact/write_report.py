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
         'clean_anchor_native':'同包 clean 表征','rival_margin_native':'同包与易混间隔'}
scores=a['scores']
def pct(n,d):
    return f'{n:,}/{d:,}（{n/d:.2%}）'
def cells(*args):
    return '| '+' | '.join(map(str,args))+' |'
def head(*args):
    return [cells(*args),cells(*['---']*len(args))]
out=[title,'','## N607 执行记录','',
     '发布包源端与远端 SHA 一致，远端编译通过。两组分别在物理 GPU 7 和 GPU 2 完成训练，真实源 IQ 无目标查询检查通过，进程、实际显卡、工作目录和日志已核对。两份冻结权重在本机独立加载。','',
     '种子 2026113021，两组同父权重、各 15,000 步，训练批次均为 8 个 L_s 和 8 个 U_s 包。AdamW 初始学习率 4×10⁻⁵，余弦下限 2×10⁻⁶，梯度裁剪 1。几何项权重 0.35，两个版本均保持 313,796 参数、8,192 点输入输出和原 E104 默认头。每组强扰动 79,923 次，训练期间没有读取 U_s 真值、V、目标观测、正式 practical 视图或仿真真值。','',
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
       '各训练组在启动首个源批次，用冻结的真实 E104 验证真标签、伪标签和附加几何损失的梯度均到达恢复器。','']
out+=head('路径','原 L_s 分类梯度范数','原 U_s 伪标签梯度范数','同包几何梯度范数','加权几何梯度／带标签分类梯度')
for arm in stages:
    q=a['smoke'][arm]
    out.append(cells(display[arm],f"{q['CE_to_G']:.4f}",f"{q['pseudo_CE_to_G']:.4f}",
         f"{q['geometry_to_G']:.4f}",f"{.35*q['geometry_to_G']/q['CE_to_G']:.2%}"))
geometry_file=local/'heldout-geometry-source.json'
if geometry_file.is_file():
    geometry=json.loads(geometry_file.read_bytes())
    assert geometry['n_packets']==300 and geometry['prototype_count']==2800 and not geometry['target_reads']
    assert all(q['matched_registered_predictions'] and q['head_correct']==scores[mode]['by_scene'][view]
               for view,readouts in geometry['views'].items() for mode,q in readouts.items())
    out+=['','## 冻结后源域指纹检查','',
         '按原 Full 源域 300 个物理包比较固定 E104 的表征。先固定表征和分类输出，才连接源 V 真值。间隔均以正确类别减最强错误类别计算，表格列出中位数。','']
    out+=head('场景','路径','同包 clean 余弦','相对间隔缺口','原型分类间隔','E104 分类间隔','E104 正确数')
    for view in ('clean',views[-1]):
        for mode in ('direct',parent,*stages):
            q=geometry['views'][view][mode]
            out.append(cells(names[views.index(view)],display[mode],
               *(f"{q[key]['p10_p50_p90'][1]:.4f}" for key in
                 ('clean_cosine','relative_shortfall','true_tx_prototype_margin','true_tx_head_margin')),
               q['head_correct']))
    out+=['','低城区相对间隔缺口中位数从 0.9310 降到 0.9008。原型最近邻的判对数由 179 降到 174。E104 真类间隔均值由 1.6425 升至 1.7043，中位数由 0.9136 降至 0.8704，第 10 百分位从 −1.6497 降到 −1.6777。训练约束在其指定方向上的缺口中位数缩小，E104 的分类间隔中位数和低分端均下降，最终少判对 5 包。','',
          '[七景源域指纹检查](heldout-geometry-source.json) · [诊断代码](heldout_geometry.py)']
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
         '对照只要求恢复包表征接近同包 clean。相对原生父版六景净增 10 次、低城区净增 3 包，两项 95% 配对区间均跨零。间隔组相对同预算对照，六景改对 22 次、改错 31 次，低城区改对 6 包、改错 11 包。四台源接收机的六景净减，一台净增。Clean 两组均为 298/300，判对的物理包一致。','',
         '本次预登记只允许间隔组在源域达标后进入正式测试。同包对照比父版多训练 15,000 步，当前差异同时包含继续训练与同包损失的影响。两组在源域的差异均保留配对区间。','',
         '已验证的原生父版正式 Full 为六景 145,795/180,000（80.9972%）、低城区 18,154/30,000（60.5133%）、Clean 28,578/30,000（95.26%）。六景距目标还差 16,205 次判对，低城区还差 7,346 包，Clean 高于门槛 12 包。 [当前正式 Full 报告](../20261127-phase1-lora-raw8192-e104-strong-s2026113011-r01/report.md)']
(folder/'report.md').write_text('\n'.join(out)+'\n',encoding='utf-8')
