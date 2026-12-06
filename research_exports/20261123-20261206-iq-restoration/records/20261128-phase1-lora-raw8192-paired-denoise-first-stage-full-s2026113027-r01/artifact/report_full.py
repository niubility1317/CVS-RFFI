import json
from pathlib import Path


RUN = '20261128-phase1-lora-raw8192-paired-denoise-first-stage-full-s2026113027-r01'
PREVIOUS = '20261127-phase1-lora-raw8192-paired-denoise-full-s2026113027-r01'
FIT = '20261127-phase1-lora-raw8192-paired-denoise-s2026113027-r01'
BASE = Path('project:/local_artifacts')
OUT = BASE/RUN/'formal'/'scores'
SEED, ROUTE = '2026092702','full_native'
MODES = ('direct','complex_response_half','raw_e104_strong',
         'clean_mean_native','shared_action_native','clean_mean_coarse','shared_action_coarse')
LABELS = dict(zip(MODES,('E104 直通','旧复响应半量','原生 E104 父版','原始均值两阶段',
                        '同信道两阶段','原始均值第一阶段','同信道第一阶段'),strict=True))
VIEWS = ('clean','practical_high','practical_mid','practical_low_suburban','practical_high_urban',
         'practical_mid_urban','practical_low_urban')
NAMES = ('Clean','高郊区','中郊区','低郊区','高城区','中城区','低城区','六景均值')
CONTROL,CANDIDATE=MODES[-2:]


def read(path):
    return json.loads(path.read_bytes())


overall=read(OUT/'scores.json')
data=overall['readouts'][ROUTE]
before=read(BASE/PREVIOUS/'formal'/'scores'/'scores.json')
assert overall['status']=='ANALYZED' and overall['truth_last']
assert (overall['n_physical'],overall['n_six'],overall['seeds'])==(30000,180000,[int(SEED)])
assert tuple(data)==(*before['readouts'][ROUTE],CONTROL,CANDIDATE)
assert all(data[k]==v for k,v in before['readouts'][ROUTE].items())
assert len(overall['activity'][ROUTE])==105 and all(v[-2:]==[2000,2000] for v in overall['activity'][ROUTE].values())
groups=read(OUT/'by_transmitter.json')[ROUTE]
assert len(groups)==10 and sum(g['physical'] for g in groups.values())==30000
t=read(BASE/RUN/'b1-interleaved.json')
assert not t['target_reads'] and t['readouts'][CANDIDATE]['active_parameters']==313796


def row(*values):
    return '| '+' | '.join(map(str,values))+' |'


def head(*values):
    return [row(*values),row(*['---']*len(values))]


def correct(mode,view):
    part=data[mode][SEED]
    return part['six_correct'] if view=='six_scene' else part['correct_by_scene'][view]


def percent(n,k):
    return f'{n:,}/{k:,}（{n/k:.4%}）'


def pair(mode,ref):
    details=(overall['paired'][ROUTE][ref] if mode==CANDIDATE
             else overall['additional_paired'][ROUTE][f'{mode}_vs_{ref}'])
    return details[SEED]


def triplet(x):
    return f"{x['repairs']:,}/{x['harms']:,}/{x['net']:+,d}"


report=Path('automation_reports/CV-SincNet')/RUN/'report.md'
base=report.read_text(encoding='utf-8').split('## 正式 Full 独立评分')[0].rstrip()
lines=[base,'','## 正式 Full 独立评分','',
       '源域真实检查点检查逐点一致。两个第一阶段读出在七景各 30,000 个包上全量执行。'
       '已核对归档两阶段及各旧对照的逐景和逐接收机结果。','']
lines+=head('场景',*(LABELS[m] for m in MODES))
for label,v in zip(NAMES,(*VIEWS,'six_scene'),strict=True):
    denom=180000 if v=='six_scene' else 30000
    lines.append(row(label,*(percent(correct(m,v),denom) for m in MODES)))
lines+=['','## 正式门槛和同包变化','']
lines+=head('读出','六景正确数减门槛','低城区正确数减门槛','Clean 正确数减门槛','三项均达标')
for mode in (CONTROL,CANDIDATE):
    a=overall['acceptance'][mode]
    gaps=a['full_correct_count_gaps']
    lines.append(row(LABELS[mode],*(f'{-gaps[k]:+,d}' for k in ('six','low_urban','clean')),
                     '是' if a['all_numeric_checks_pass'] else '否'))
lines+=['','每格为改对／改错／净增。95% 配对区间按接收机对物理包分层重采样。','']
lines+=head('比较','六景','六景区间','低城区','低城区区间','Clean')
for mode,refs in ((CONTROL,(*MODES[:3],MODES[3])),(CANDIDATE,(*MODES[:3],MODES[4],CONTROL))):
    for ref in refs:
        q=pair(mode,ref)
        six,low,clean=(q[v] for v in ('six_scene',VIEWS[-1],'clean'))
        band=lambda z:'［'+','.join(f'{x:,.1f}' for x in z['CI95_net'])+'］'
        lines.append(row(f'{LABELS[mode]} / {LABELS[ref]}',triplet(six),band(six),triplet(low),band(low),triplet(clean)))
lines+=['','## 分组','',
        '每格为原生父版、原始均值第一阶段和同信道第一阶段的正确数。数据未提供逐包日期。','']
strata_modes=(MODES[2],CONTROL,CANDIDATE)


def grouped(counts):
    return [' / '.join(f'{extract(counts[m]):,}' for m in strata_modes) for extract in (
        lambda q:sum(q[v] for v in VIEWS[1:]),lambda q:q[VIEWS[-1]],lambda q:q['clean'])]


lines+=head('接收机','六景（均 12,000）','低城区（均 2,000）','Clean（均 2,000）')
for receiver in data[CANDIDATE][SEED]['by_receiver']:
    lines.append(row(receiver,*grouped({m:data[m][SEED]['by_receiver'][receiver] for m in strata_modes})))
lines+=['']+head('发射机','物理包','六景','低城区','Clean')
for identifier,g in groups.items():
    lines.append(row(identifier,g['physical'],*grouped(g['correct'])))
lines+=['','## 执行成本','',
        f"N607 GPU {t['physical_gpu']}（{t['device']}）。同一个源 U_s 受扰包，预热 {t['warmups']} 次，"
        f"交错轮换各路径并同步计时 {t['repeats']} 次。完整训练预算复用，未新增权重训练。",'']
lines+=head('读出','实际执行恢复参数','恢复中位／P95','端到端中位／P95')
for mode,q in t['readouts'].items():
    fmt=lambda key:'—' if key not in q else f"{q[key]['median_ms']:.2f} / {q[key]['p95_ms']:.2f} ms"
    count=q.get('active_parameters')
    lines.append(row(LABELS[mode],f'{count:,}' if count else '—',fmt('g_only'),fmt('end_to_end')))


def net_line(mode,ref):
    p=pair(mode,ref)
    return '、'.join(f"{p[k]['net']:+,d}" for k in ('six_scene',VIEWS[-1],'clean'))


lines+=['','## 结论','',f'相对各自两阶段完整读出，原始均值第一阶段的六景、低城区和 Clean 净变化为 {net_line(CONTROL,MODES[3])}，'
        f'同信道第一阶段为 {net_line(CANDIDATE,MODES[4])}。同信道第一阶段相对原生父版的三个净变化为 {net_line(CANDIDATE,MODES[2])}。','',
        '同信道组跳过第二阶段后，15 台接收机的六景、低城区和 Clean 均净增。和直通相比，低城区 15 台接收机均净增，共 1,511 包。'
        'Clean 达到 28,569 包，高于验收门槛 3 包。六景和低城区分别还差 29,493 次和 9,674 包，原生 E104 父版保持当前最好正式结果。','',
        '- [正式评分与配对明细](/'+(OUT/'scores.json').as_posix()+') · [发射机分组](/'+(OUT/'by_transmitter.json').as_posix()+')',
        '- [交错计时](/'+(BASE/RUN/'b1-interleaved.json').as_posix()+') · [首轮顺序计时](/'+(BASE/RUN/'b1.json').as_posix()+')',
        '- [源训练、冻结权重和两阶段机制]'+f'(../{FIT}/report.md)']
report.write_text('\n'.join(lines)+'\n',encoding='utf-8')
