import json
from pathlib import Path


ROOT = Path('project:/local_artifacts')
RUN = '20261128-phase1-lora-raw8192-spectral-innovation-s2026113031-r01'
TRAINING = '20261128-phase1-lora-raw8192-spectral-innovation-s2026113031-r01'
PARENT = '20261127-phase1-lora-raw8192-e104-strong-s2026113011-r01'
FOLDER = ROOT/RUN/'formal'/'scores'
SEED, ROUTE = '2026092702', 'full_native'
CAND, CONTROL = 'spectral_innovation_native', 'baseline_continue_native'
modes = ('direct','complex_response_half','raw_e104_strong',CONTROL,CAND)
display = dict(zip(modes,('E104 直通','旧复响应半量','原生 E104 父版','原损失续训','分频残差更新'),strict=True))
views = ('clean','practical_high','practical_mid','practical_low_suburban','practical_high_urban',
         'practical_mid_urban','practical_low_urban')
names = ('Clean','高郊区','中郊区','低郊区','高城区','中城区','低城区','六景')


def read(path):
    return json.loads(path.read_bytes())


primary = read(FOLDER/'scores.json')
history = read(ROOT/PARENT/'formal'/'scores'/'scores.json')
score = primary['readouts'][ROUTE]
assert primary['status']=='ANALYZED' and primary['truth_last'] and tuple(primary['readouts'])==(ROUTE,)
assert (primary['n_physical'],primary['n_six'],primary['seeds'])==(30000,180000,[int(SEED)])
assert all(score[key]==old for key,old in history['readouts'][ROUTE].items())
assert len(primary['activity'][ROUTE])==105 and all(p[-2:]==[2000,2000] for p in primary['activity'][ROUTE].values())
tx = read(FOLDER/'by_transmitter.json')[ROUTE]
assert sum(group['physical'] for group in tx.values())==30000


def row(*cells):
    return '| '+' | '.join(map(str,cells))+' |'


def table(*cells):
    return [row(*cells),row(*['---']*len(cells))]


def correct(mode,site):
    values = score[mode][SEED]
    return values['six_correct'] if site=='six_scene' else values['correct_by_scene'][site]


def pct(n,d):
    return f'{n:,}/{d:,}（{n/d:.4%}）'


def measure(values,site):
    return sum(values[v] for v in views[1:]) if site=='six_scene' else values[site]


def grouped(values):
    positions = ('six_scene',views[-1],'clean')
    return [' / '.join(f'{measure(values[m],position):,}' for m in modes[-3:]) for position in positions]


report = Path('automation_reports/CV-SincNet')/RUN/'report.md'
body = report.read_text(encoding='utf-8').split('## 正式 Full 独立评分')[0].rstrip()
lines = [body,'','## 正式 Full 独立评分','',
         '两组权重各在 20,000 步冻结，进入同一批 30,000 个物理包、15 台未见接收机的正式评分。三个分片全部固定后，独立评分程序连接官方真值，已逐景和逐接收机核对归档对照。','']
lines += table('场景',*(display[m] for m in modes))
for label,v in zip(names,(*views,'six_scene'),strict=True):
    n = 180000 if v=='six_scene' else 30000
    lines.append(row(label,*(pct(correct(m,v),n) for m in modes)))

lines += ['','## 正式门槛','']
lines += table('路径','六景距 162,000','低城区距 25,500','Clean 距 28,566','三项均达标')
for mode in (CONTROL,CAND):
    state=primary['acceptance'][mode]
    gaps=state['full_correct_count_gaps']
    lines.append(row(display[mode],*(f'{-gaps[k]:+,d}' for k in ('six','low_urban','clean')),
                     '是' if state['all_numeric_checks_pass'] else '否'))
lines += ['','差值为实测正确数减门槛。','',
          '## 同包纠错','',
          '每格依次为改对、改错和净增。95% 区间在每个接收机内按物理包配对重采样。','']
lines += table('比较','六景改对／改错／净增','六景区间','低城区改对／改错／净增','低城区区间','Clean 改对／改错／净增')


def delta(z):
    return f"{z['repairs']:,}/{z['harms']:,}/{z['net']:+,d}"


def interval(z):
    return '［'+'，'.join(f'{v:.1f}' for v in z['CI95_net'])+'］'


for mode,refs in ((CONTROL,modes[:3]),(CAND,modes[:-1])):
    for ref in refs:
        q = (primary['paired'][ROUTE][ref] if mode==CAND else primary['additional_paired'][ROUTE][f'{mode}_vs_{ref}'])[SEED]
        six, low, clean = (q[k] for k in ('six_scene',views[-1],'clean'))
        lines.append(row(f'{display[mode]} / {display[ref]}',delta(six),interval(six),delta(low),interval(low),delta(clean)))

lines += ['','## 分组','',
          '分组正确数按原生父版、原损失续训、分频残差更新的顺序并列。数据档案未提供逐包日期。','']
lines += table('接收机','六景（各 12,000）','低城区（各 2,000）','Clean（各 2,000）')
for receiver in score[CAND][SEED]['by_receiver']:
    counts={m:score[m][SEED]['by_receiver'][receiver] for m in modes[-3:]}
    lines.append(row(receiver,*grouped(counts)))
lines+=['']+table('发射机','物理包数','六景','低城区','Clean')
for name,group in tx.items():
    lines.append(row(name,group['physical'],*grouped(group['correct'])))
lines += ['', '## 正式比较结论', '']
for mode, refs in ((CONTROL,(modes[2],)),(CAND,(CONTROL,modes[2]))):
    for ref in refs:
        q = (primary['paired'][ROUTE][ref] if mode == CAND else
             primary['additional_paired'][ROUTE][f'{mode}_vs_{ref}'])[SEED]
        diffs = [q[k]['net'] for k in ('six_scene',views[-1],'clean')]
        lines.append(f"{display[mode]}较{display[ref]}的六景、低城区和 Clean 正确数差值依次为 {diffs[0]:+,d}、{diffs[1]:+,d} 和 {diffs[2]:+,d}。")
lines += ['', '- [正式七景评分、分组和配对区间](/'+(FOLDER/'scores.json').as_posix()+')',
          '- [发射机分组](/'+(FOLDER/'by_transmitter.json').as_posix()+')']
report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
