
from pathlib import Path
import json,sys
root=Path('project:/local_artifacts')
new=sys.argv[1]
old='20261126-diagnostic-wisig-practical-probe-s2026112601-r03'
load=lambda p:json.loads(p.read_text(encoding='utf-8'))
base,s=[load(root/a/'scores.json') for a in (old,new)]
assert all(q['receive_only'] and q['truth_side_last'] and q['status']=='ANALYZED' for q in (base,s))
for name,r in base['results'].items():
 new_result=s['results'][name]
 for label,left,right in [('all',r['aggregate'],new_result['aggregate']),
                         *((k,v,new_result['scenes'][k]) for k,v in r['scenes'].items())]:
  assert all(abs(value-right[k])<1e-11 for k,value in left.items()),(name,label,left,right)
def cell(x):
 return ' | '.join([*(f'{100*x[k]:.3f}%' for k in ('mean','p90','p95')),
                    *(f'{x[k]:.3f} dB' for k in ('noise_median','noise_p95'))])
arms=[
 ('coherence_gate','线性门控＋原保护带'),
 ('coherence_gate_colored','线性门控＋有色校正'),
 ('coherence_gate_pooled','线性门控＋正交方向合并'),
 ('conservative_gate_pooled','保守门控＋正交方向合并'),
 ('coherence_gate_protected_noise','线性门控＋保守方差修正')]
lines=['# Practical 共用前导投影与保守方差修正','',
 'N607 执行、完整预测与独立评分均为 VERIFIED。仍使用同 128 个源 V 包、六个 Practical Residual 场景、同一 R07 参考与两组复高斯探针。估计器只读当前 256 点接收 IQ；评分端在五组结果冻结后读参考。','',
 '对前四组逐场景和总体的所有已登记统计做独立读回比对，在数值容差内与 r03 一致。第五组沿用线性门控的算子，对高保护带功率时的方差校正幅度作保守收缩。收缩强度只从源 U 的保护带功率统计确定。','']
for g,t in [('practical_low_urban','Low Urban'),('aggregate','六场景汇总')]:
 lines+=['## '+t,'','| 方法 | 探针均值 | P90 | P95 | 方差误差中位数 | 方差误差 P95 |',
         '| --- | ---: | ---: | ---: | ---: | ---: |']
 for arm,label in arms:
  o=s['results'][arm]
  v=o['aggregate'] if g=='aggregate' else o['scenes'][g]
  lines.append(f'| {label} | {cell(v)} |')
 lines.append('')
t=s['speed']
gain=100*(1-t['candidate_median']/t['baseline_median'])
lines+=['## 耗时与达标情况','',
        f"N607 单线程在同进程交替计时 {t['packets']} 个源 U 包。旧实现中位数 {t['baseline_median']:.3f} ms、P95 {t['baseline_p95']:.3f} ms；共用投影后中位数 {t['candidate_median']:.3f} ms、P95 {t['candidate_p95']:.3f} ms。中位耗时减少 {gain:.1f}%，新实现多输出一个方差候选。".replace('；','。'),
        '',
        '当前同参考探针和方差精度尚未达到绝对门槛。当前证据覆盖原 R07 的六个 Practical Residual 场景。运行代码 ab0cb16fe199334b180947bd66025bb6d17c5bb4。']
q=Path('automation_reports/CV-SincNet')/new/'report.md'
q.write_text('\n'.join(lines)+'\n',encoding='utf-8')

