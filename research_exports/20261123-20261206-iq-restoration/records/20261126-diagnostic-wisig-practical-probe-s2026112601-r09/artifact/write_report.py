
from pathlib import Path
import json,sys
root=Path('project:/local_artifacts')
run=sys.argv[1]
base='20261126-diagnostic-wisig-practical-probe-s2026112601-r07'
load=lambda p:json.loads(p.read_text(encoding='utf-8'))
prior,score=[load(root/name/'scores.json') for name in (base,run)]
assert all(x['status']=='ANALYZED' and x['receive_only'] and x['truth_side_last'] for x in (prior,score))
assert all(prior[k]==score[k] for k in ('reference','packets','probes','probe_seed'))
a=prior['results']['soft_sparse_gate']; b=score['results']['frozen_soft_sparse']
def agrees(a,b):
 return all(abs(v-b[k])<1e-10 for k,v in a.items())
assert agrees(a['aggregate'],b['aggregate']) and all(agrees(v,b['scenes'][k]) for k,v in a['scenes'].items())
lines=['# Practical 主径与回波交叉拟合门控','',
       'N607 完整预测和独立评分均从产物核实。R07 控制臂与原冻结软稀疏头的所有逐场景及汇总统计一致。每个方法推理仅读当前接收 IQ。沿用六个 Practical Residual 场景、原 128 个源 V 包和两组固定探针。所有预测冻结后才接入同一 R07 参考。','',
       '4096 个源 U 包按物理包分四折，使用折外响应拟合门控的直接路径和回波修正。192 个互斥源 U 包用于固定带宽、正则和修正强度。噪声方差输出沿用同一冻结估计。','',
       '| 方法 | 六场景均值 | Low Urban 均值 | Low Urban P90 | Low Urban P95 |',
       '| --- | ---: | ---: | ---: | ---: |']
for arm,a in score['results'].items():
 g=a['aggregate']; l=a['scenes']['practical_low_urban']
 lines.append(f"| {arm} | {g['mean']*100:.3f}% | {l['mean']*100:.3f}% | {l['p90']*100:.3f}% | {l['p95']*100:.3f}% |")
lines+=['| 目标 | <0.5% | <1% | <2% | <2% |','']
a=score['results']['frozen_soft_sparse']; b=score['results']['crossfit_path_weights']
x=[a['aggregate']['mean'],*(a['scenes']['practical_low_urban'][k] for k in ('mean','p90','p95'))]
y=[b['aggregate']['mean'],*(b['scenes']['practical_low_urban'][k] for k in ('mean','p90','p95'))]
lines+=[f"按表中顺序，本次校准使 {sum(z<t for z,t in zip(y,x))} 项下降，{sum(z>t for z,t in zip(y,x))} 项上升。四项达标要求在同一方法内同时判定。",'']
sp=score['speed']
lines+=[f"同时计算两臂的单线程中位耗时 {sp['candidate_median']:.3f} ms/包，P95 {sp['candidate_p95']:.3f} ms/包。"]
(Path('automation_reports/CV-SincNet')/run/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

