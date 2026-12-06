import json
from pathlib import Path

local=Path('project:/local_artifacts')
run='20261127-phase1-lora-raw8192-clean-margin-s2026113021-r01'
artifact=local/run/'formal'
candidate='rival_margin_native'
old='raw_e104_strong'
seed='2026092702'
route='full_native'
scenes=('clean','practical_high','practical_mid','practical_low_suburban','practical_high_urban','practical_mid_urban','practical_low_urban','six_scene')
names=('Clean','高强度郊区','中强度郊区','低强度郊区','高强度城区','中强度城区','低强度城区','六景合计')

def read(p):
    return json.loads(p.read_bytes())

report=read(artifact/'scores'/'scores.json')
assert report['status']=='ANALYZED' and report['truth_last']
assert (report['n_physical'],report['n_six'],report['seeds'])==(30000,180000,[int(seed)])
assert tuple(report['readouts'])==(route,)
r=report['readouts'][route]
h=read(local/'20261127-phase1-lora-raw8192-e104-strong-s2026113011-r01'/'formal'/'scores'/'scores.json')['readouts'][route]
assert all(r[key]==row for key,row in h.items())
assert len(report['activity'][route])==105
assert all(v[-1]==2000 for v in report['activity'][route].values())
gaps=report['acceptance']['full_correct_count_gaps']
pair=report['paired'][route]
reference=('direct','complex_response_half',old)
code=chr(96)
lines=['','## 正式 Full 独立评分','',
       '冻结原 E104。15 台未见接收机，各 2,000 个同一物理包。所有七景均实际调用恢复器。三个分片完全固定后，本机独立程序连接发布方 TX 真值。已核对各归档对照的逐景、逐接收机正确数与历史正式评分逐项一致。',
       '','| 场景 | E104 直通 | 旧复响应半量 | 上一版原生 E104 恢复 | 原生 clean 指纹间隔 | 相对上一原生 E104的净增 |',
       '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']

def n(mode,v):
    row=r[mode][seed]
    return row['six_correct'] if v=='six_scene' else row['correct_by_scene'][v]

def cells(c,total):
    return f'{c:,}（{c/total:.4%}）'

for name,v in zip(names,scenes,strict=True):
    total=180000 if v=='six_scene' else 30000
    fields=[cells(n(m,v),total) for m in (*reference,candidate)]
    lines.append('| '+' | '.join((name,*fields,f'{n(candidate,v)-n(old,v):+,d}'))+' |')
lines.extend(['','| 对照 / 场景 | 改对 | 改错 | 净增 | 95% 配对区间 |',
              '| --- | ---: | ---: | ---: | ---: |'])
for mode,title in zip(reference,('直通','旧复响应半量','上一版原生 E104 恢复'),strict=True):
    for v,label in (('six_scene','六景'),('practical_low_urban','低城区'),('clean','Clean')):
        p=pair[mode][seed][v]
        low,high=p['CI95_net']
        lines.append(f"| {title} / {label} | {p['repairs']:,} | {p['harms']:,} | {p['net']:+,d} | ［{low:.1f}，{high:.1f}］ |")
lines.extend(['', '相对正式门槛的正确数余量（候选减去门槛）为六景 '
              +f"{-gaps['six']:+,d}、低城区 {-gaps['low_urban']:+,d}、clean {-gaps['clean']:+,d}。",
              '区间使用同一包的七景结果，按接收机分层重采样。已暴露历史对照作为同包参考，目标成绩仅报告。',
              '', '### 接收机分组','',
              '比较当前候选和上一版原生 E104 恢复。分组内场景分母为 2,000，六景分母为 12,000。',
              '', '| 接收机 | 六景候选 / 对照 / 净增 | 低城区候选 / 对照 / 净增 | Clean 候选 / 对照 / 净增 |',
              '| --- | ---: | ---: | ---: |'])
rx1,rx0=(r[mode][seed]['by_receiver'] for mode in (candidate,old))
for rx,a in rx1.items():
    b=rx0[rx]
    c=[(sum(a[v] for v in scenes[1:-1]),sum(b[v] for v in scenes[1:-1]))]
    c.extend((a[v],b[v]) for v in ('practical_low_urban','clean'))
    lines.append('| '+' | '.join((rx,*(f'{x:,} / {y:,} / {x-y:+,d}' for x,y in c)))+' |')
tx_path=artifact/'scores'/'by_transmitter.json'
if tx_path.exists():
    tx=read(tx_path)[route]
    lines.extend(['','### 发射机分组','',
        '| TX | 物理包 | 六景候选 / 对照 / 净增 | 低城区候选 / 对照 / 净增 | Clean 候选 / 对照 / 净增 |',
        '| --- | ---: | ---: | ---: | ---: |'])
    for identifier,group in tx.items():
        a,b=(group['correct'][mode] for mode in (candidate,old))
        c=[(sum(a[v] for v in scenes[1:-1]),sum(b[v] for v in scenes[1:-1]))]
        c.extend((a[v],b[v]) for v in ('practical_low_urban','clean'))
        lines.append('| '+' | '.join((identifier,str(group['physical']),*(f'{x:,} / {y:,} / {x-y:+,d}' for x,y in c)))+' |')
else:
    lines.extend(['','发射机分组待独立复算。'])
lines.extend(['','- [正式 Full 分数与逐景配对](/'+(artifact/'scores'/'scores.json').as_posix()+')。'])
if tx_path.exists():
    lines.append('- [发射机分组](/'+tx_path.as_posix()+')。')
lines+=['','数据档案未提供逐包日期。','']
path=Path.cwd()/'automation_reports'/'CV-SincNet'/run/'report.md'
body=path.read_text(encoding='utf-8')
assert '## 正式 Full 独立评分' not in body
body=body.split('## 正式 Full 执行')[0].rstrip()+chr(10)
path.write_text(body+'\n'.join(lines),encoding='utf-8')
