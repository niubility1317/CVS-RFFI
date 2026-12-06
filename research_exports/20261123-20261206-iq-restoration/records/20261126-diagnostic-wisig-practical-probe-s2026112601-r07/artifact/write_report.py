
from pathlib import Path
import json,sys
root=Path('project:/local_artifacts')
run=sys.argv[1]
base='20261126-diagnostic-wisig-practical-probe-s2026112601-r06'
load=lambda p:json.loads(p.read_text(encoding='utf-8'))
a,b=[load(root/k/'scores.json') for k in (base,run)]
src=load(root/run/'source.json')
assert b['receive_only'] and b['truth_side_last'] and b['status']=='ANALYZED'
assert all(a[k]==b[k] for k in ('reference','probes','packets','probe_seed'))
assert tuple(src[k] for k in ('physical_fit','physical_hold','base_fit_retained','base_hold_retained','legacy_physical_overlap'))==(4096,192,768,192,0)
lines=['# Practical 同路线源域 4096 包嵌套扩样','',
       'N607 预测和独立评分均从实际产物核实。整个源域训练集由原 768 个源 U 物理包及新增 3328 个互异源 U 包组成。192 个源 U 验证包 unchanged，且与训练包互斥。每包只从归档取得合法 Practical Residual 接收 IQ。'.replace('unchanged','与上一轮一致'),'',
       '推理接收单包 IQ。两轮均使用相同的六个 Practical Residual 场景、同一批 128 个源 V 包、相同两组复高斯探针和同一 R07 参考。所有预测冻结后才连接参考。','',
       '| 训练规模 | 方法 | 六场景均值 | 六场景 P90 | 六场景 P95 | Low Urban 均值 | Low Urban P90 | Low Urban P95 |',
       '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
def parts(stats):
 return ' | '.join(f'{stats[k]*100:.3f}%' for k in ('mean','p90','p95'))
for count,d in ((768,a),(4096,b)):
 for arm,r in d['results'].items():
  lines.append(f"| {count} | {arm} | {parts(r['aggregate'])} | {parts(r['scenes']['practical_low_urban'])} |")
speed=b['speed']
lines+=['',f"扩样后同时计算两个候选的 N607 单线程耗时中位数为 {speed['candidate_median']:.3f} ms/包，P95 为 {speed['candidate_p95']:.3f} ms/包。方差估计沿用原冻结路径。",'',
       '此对照检验扩样及随样本数增加而扩大的源域正则选择。三个当前明确的门槛为六场景均值 0.5%、Low Urban 均值 1%、Low Urban P90 2%。Low Urban P95 同步报告。']
(Path('automation_reports/CV-SincNet')/run/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')

