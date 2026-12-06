
from pathlib import Path
import json,sys
root=Path('project:/local_artifacts')
new=sys.argv[1]
old='20261126-diagnostic-wisig-practical-probe-s2026112601-r01'
history='20261125-phase1-wisig-original-dura-adaptive-m1-r01'
load=lambda path:json.loads(path.read_text(encoding='utf-8'))
a,b=[load(root/r/'scores.json') for r in (old,new)]
h=load(root/history/'matched_operator_comparison_results.json')
assert all(x['receive_only'] and x['truth_side_last'] and x['status']=='ANALYZED' for x in (a,b))
def row(result,arm,scene):
 x=result['results'][arm]
 return x['aggregate'] if scene=='aggregate' else x['scenes'][scene]
def tab(x):
 return ' | '.join(f'{100*x[k]:.3f}%' for k in ('mean','p90','p95'))
lines=['# Practical 源域实收多视图相对算子','',
       'N607 执行和独立评分均为 VERIFIED。评测合同与上一轮相同。使用同一 128 个源 V 物理包、六个 Practical Residual 场景、两组固定复高斯探针和同一 R07 参考算子。全部预测冻结后独立读取参考。','',
       '从 96 个源 U 物理包的接收多视图构造相对算子。同一物理包内，从当前场景以外挑选保护带功率最低的最多三个接收视图，生成离线参考。当前场景的默认和增强观测均从参考池排除。48 个独立源 U 物理包用于从相对参考的随机探针误差选择正则强度。推理只输入一份当前包的 Practical 接收 IQ 和冻结模型。','']
variants=[(a,'pilot_phase','第一轮前导相位'),(a,'pilot_echo','第一轮前导相位与回波'),
          (b,'relative_source','接收多视图相对估计'),(b,'relative_weak_tail','接收多视图相对估计 · 弱信号加权')]
for scene,title in [('practical_low_urban','Low Urban 随机探针误差'),('aggregate','六场景汇总随机探针误差')]:
 lines+=['## '+title,'','| 方法 | 均值 | P90 | P95 |','| --- | ---: | ---: | ---: |']
 for data,arm,name in variants:
  lines.append(f'| {name} | {tab(row(data,arm,scene))} |')
 j=len(h['order_wave'])+h['order_probe'].index('adaptive_structure')
 lines.append(f"| 历史配对 Adaptive 直接转换 | {h['mean'][scene][j]*100:.3f}% | {h['p90'][scene][j]*100:.3f}% | 历史未留存 |")
 lines.append('')
r=row(b,'relative_source','practical_low_urban')
m=row(b,'relative_source','aggregate')
lines+=['## 方差、耗时与范围','',
        f"方差继续用保护带估计。六场景的方差绝对误差中位数为 {m['noise_median']:.3f} dB、P95 为 {m['noise_p95']:.3f} dB。Low Urban 为 {r['noise_median']:.3f} dB 和 {r['noise_p95']:.3f} dB。",'',
        f"单线程同时计算两个相对算子，48 个源域 U 包时延中位数 {b['speed']['candidate_median']:.3f} ms，P95 {b['speed']['candidate_p95']:.3f} ms。",'',
        '本轮只对原 R07 归档中六个 Practical Residual 场景给出同参考探针结论。五项总体精度目标尚未达成。运行代码 99818282a9d8f7f11539f233d9f26775939ac457。']
out=Path('automation_reports/CV-SincNet')/new/'report.md'
out.write_text('\n'.join(lines)+'\n',encoding='utf-8')

