
from pathlib import Path
import sys,json
root=Path('project:/local_artifacts')
run=sys.argv[1]
old='20261126-diagnostic-wisig-practical-received-s2026112512-r01'
weighted='20261126-diagnostic-wisig-practical-received-weighted-s2026112512-r01'
runs=[old,weighted,run]
scores=[json.loads((root/name/'scores.json').read_text(encoding='utf-8')) for name in runs]
assert all(s['receive_only'] and s['truth_side_last'] and s['status']=='ANALYZED' for s in scores)
variants=((0,'raw_and_guard','未处理接收波形＋保护带'),
          (0,'receive_covariance','初版等权协方差'),
          (1,'weighted_colored_guard','加权协方差＋有色校正'),
          (2,'receive_gate','噪声分流'),
          (2,'receive_gate_conservative_variance','噪声分流＋稳健方差'))
def line(title,x):
 return '| '+title+' | '+' | '.join(f'{x[k]*100:.3f}%' for k in ('mean','p90','p95'))+' | '+' | '.join(f'{x[k]:.3f} dB' for k in ('noise_median','noise_p95'))+' |'
def header():
 return ('| 方法 | 波形均值 | 波形 P90 | 波形 P95 | 方差绝对误差中位数 | 方差绝对误差 P95 |',
         '| --- | ---: | ---: | ---: | ---: | ---: |')
lines=['# Practical 仅接收 IQ 按噪声分流','',
       'N607 运行和独立评分均为 VERIFIED。两个波形先验复用只从 96 个源 U 物理包的接收 IQ 得到的配置。使用 48 个独立源 U 包优化保护带功率分流的中点与斜率。60 个源 V 物理包只进入预测和评分，覆盖 24 个原始条件及 13 个双倍功率条件。评分核对两组预测的完整性后读取参考。','']
for key,title in [('primary','24 个原始条件'),('low_urban','Low Urban 四个条件'),('doubled','13 个双倍功率条件')]:
 lines.extend(['## '+title,'',*header()])
 for idx,arm,label in variants:
  lines.append(line(label,scores[idx]['results'][arm][key]))
 lines.append('')
a=scores[2]['results']['receive_gate_conservative_variance']
p=scores[2]['speed']
stats=scores[2]['settings']
def short(row):
 return (f"波形均值 {row['mean']*100:.3f}%、P90 {row['p90']*100:.3f}%、P95 {row['p95']*100:.3f}%，"
         f"噪声方差绝对误差中位数 {row['noise_median']:.3f} dB、P95 {row['noise_p95']:.3f} dB")
lines+=['## 结论','',
        '分流加稳健方差在 24 个原始条件得到'+short(a['primary'])+'。Low Urban 得到'+short(a['low_urban'])+'。','',
        f"单线程测试 {p['packets']} 个源 U 包，耗时中位数 {p['candidate_median']:.3f} ms、P95 {p['candidate_p95']:.3f} ms，包含波形和两个方差输出。对同一源域观测方法固定后才进入独立评分。",'',
        f"源侧冻结的保护带归一化功率中点 {stats['center']:.6f}、对数斜率尺度 {stats['width']:.2f}。近于全加权的包跳过额外等权分支。",'',
        '评测波形指当前包所受信道作用后的无新增噪声波形。独立信道算子的精度未验证。']
d=Path('automation_reports/CV-SincNet')/run/'report.md'
d.write_text('\n'.join(lines)+'\n',encoding='utf-8')

