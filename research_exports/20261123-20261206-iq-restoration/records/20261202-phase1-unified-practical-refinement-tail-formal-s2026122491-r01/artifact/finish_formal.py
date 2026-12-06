import json
import sys
from pathlib import Path

base = Path('project:')
out = Path(__file__).parent
run = out.name
rb = out/'readback'
reports = base/'automation_reports/CV-SincNet'
report = reports/run/'report.md'
previous = '20261202-phase1-unified-practical-stage-tail-formal-s2026122451-r01'
last = base/'local_artifacts'/previous
candidate = '20261202-phase1-unified-practical-refinement-tail-train-s2026122491-r01'
commit = '849059cc8294847643737e5902befbdf76356006'
scores = {'lora':out/'local-score/lora/scores.json','wisig':rb/'wisig-scores.json'}
old_scores = {'lora':last/'local-score/lora/scores.json','wisig':last/'readback/wisig-scores.json'}
display = {'lora':'LoRa','wisig':'WiSig'}
base_name = {'lora':'real_gain','wisig':'dura_v1'}
base_label = {'lora':'原生实增益','wisig':'DURA v1.0'}
sizes = {'lora':30000,'wisig':168000}
priority = {'lora':{'N210-2':'n210_2','N210-3':'n210_3','Pluto-2':'pluto_2','RTL-4':'rtl_4','RTL-9':'rtl_9'},
            'wisig':{'14-7':'14-7','8-8':'8-8','7-14':'7-14'}}
fields = {'clean':'Clean','practical_high':'High','practical_mid':'Mid','practical_low_suburban':'低郊区',
          'practical_high_urban':'高城区','practical_mid_urban':'中城区','practical_low_urban':'低城区',
          'six_scene':'六景等权均值'}
key = ('clean','six_scene','practical_low_urban')

def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def pathlink(text,path):
    return f'[{text}]({path.as_posix()})'

def pct(x):
    return f'{x:.4f}%'

def pp(x):
    return f'{x:+.4f}'.replace('-','−') if x else '0.0000'

def number(x):
    return f'{x:,}'.replace('-','−')

def interval(seq):
    return f'{pp(seq[0])} 至 {pp(seq[1])}'

def accuracy(group, mode, field):
    v = group['readouts'][mode]
    return v['six_scene_accuracy_percent'] if field=='six_scene' else v[field]['accuracy_percent']

def pair(row):
    return f'{number(row["repaired"])}／{number(row["harmed"])}'

def worst(rows, comparator, metrics):
    return min(((name,field,g['paired'][comparator][field])
                for name,g in rows.items() for field in metrics),
               key=lambda t:t[2]['difference_pp'])

train = read(rb/'training-state.json')
prediction = read(rb/'prediction-state.json')
local = read(out/'local-score/state.json')
wi = read(rb/'wisig-score-state.json')
reg = read(reports/run/'experiment.json')
assert reg['code']['commit']==commit
assert train['status']=='SOURCE_FROZEN' and train['code_commit']==commit and train['target_reads']==0
assert train['selection']['method']=='refinement_full_tail' and train['selection']['source_passes']=={'lora':True,'wisig':False}
assert prediction['status']=='ALL_FORMAL_PREDICTIONS_FROZEN' and prediction['target_truth_read'] is False
assert prediction['candidate']==candidate and prediction['views']==list(fields)[:-1]
assert len(prediction['done'])==len(set(prediction['done']))==5
assert local['status']=='LORA_SCORED' and local['truth_last'] is True
assert wi['status']=='WISIG_SCORED_LORA_LOCAL_PENDING' and wi['truth_last'] is True
for shard in prediction['done']:
    values = read(rb/f'shard-{shard}.json')
    assert values['status']=='CANDIDATE_PREDICTIONS_FROZEN' and values['candidate']==candidate and values['truth_read'] is False
for side in display:
    assert read(rb/f'{side}-candidate-complete.json')['candidate']==candidate

fit,profile,current,old,both,rx,fit_info={},{},{},{},{},{},{}
for side in display:
    fit[side]=read(rb/f'{side}-fit.json')
    x=fit[side]
    assert x['code_commit']==commit and x['steps']==300 and x['fit_packets']==2560 and x['train_packets']==2048
    assert x['held_packets']==512 and x['trainable_gate_parameters']==1297 and x['native_smoke'] and x['real_cache_replay']
    assert x['source_tx_reads']==x['source_v_reads']==x['target_reads']==0
    rep=read(rb/f'{side}-source-reproduction.json')
    assert rep['direct_iq_and_predictions_match'] and rep['target_reads']==0
    profile[side]=read(rb/f'{side}-latency.json')
    assert profile[side]['batch']==1 and profile[side]['tf32'] is False
    fit_info[side]=dict(head_steps=x['steps'],physical_packets=x['fit_packets'],parameters=x['trainable_gate_parameters'],
        prepare_seconds=x['cache_setup_seconds']+x['precompute_seconds'],
        optimize_seconds=x['optimization_seconds'],audit_seconds=x['audit_seconds'],
        max_weight_diff=rep['maximum_parameter_difference'])
    result=read(scores[side])
    assert result['status']=='ANALYZED' and result['truth_last'] is True and result['target_feedback_to_weights'] is False
    assert result['candidate']==candidate
    current[side]=result['results']
    old[side]=read(old_scores[side])['results']
    full=current[side]['all_registered']
    full_old=old[side]['all_registered']
    assert full['overall']['count']==full_old['overall']['count']==sizes[side]
    assert set(full['overall']['readouts'])==set(full_old['overall']['readouts'])
    for f in fields:
        assert accuracy(full['overall'],base_name[side],f)==accuracy(full_old['overall'],base_name[side],f)
    rx[side]={}
    for printed,name in priority[side].items():
        group=full['by_receiver'][name]
        before=full_old['by_receiver'][name]
        assert group['count']==before['count']==(2000 if side=='lora' else 24000)
        pc=base_name[side]
        rx[side][printed]={f:dict(group['paired'][pc][f],
            candidate_accuracy=accuracy(group,'fusion',f),reference_accuracy=accuracy(group,pc,f),
            previous_difference_pp=before['paired'][pc][f]['difference_pp']) for f in fields}
    by_group={}
    for axis in ('by_receiver','by_transmitter'):
        by_group[axis]={'key_metrics':worst(full[axis],base_name[side],key),'all_views':worst(full[axis],base_name[side],fields)}
    group_pass=all(value['all_views'][2]['difference_pp'] >= -1.0 for value in by_group.values())
    both[side]=dict(overall=full['acceptance'], group_pass=group_pass, worst=by_group,
      matches_main_reference={f:full['overall']['paired'][base_name[side]][f] for f in key},
      practical_ci95_pp=full['overall']['paired_ci95_pp'][base_name[side]]['six_scene'],
      previous_cascade_diff_pp={f:accuracy(full['overall'],'fusion',f)-accuracy(full_old['overall'],'fusion',f) for f in key})
joint=all(entry['overall']['meets_available_controls'] and entry['group_pass'] for entry in both.values())
regfile=report.parent/'experiment.json'
summary={
    'status':'VERIFIED','run_id':run,'code_commit':commit,'truth_last':True,'joint_pass':joint,
    'same_exposed_panel_as':previous,'acceptance':both,'priority':rx,'fit':fit_info,
    'native_input':{'lora':'complex64 [B,8192]','wisig':'float32 [B,2,256], I then Q'},'profiles':profile,
    'scores':{s:str(p) for s,p in scores.items()}
}
dest=out/'analysis-evidence.json'
dest.write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
lines=[
    '# Practical 后段恢复与直接末端增益正式实验','',
    '**VERIFIED。** 两侧正式重训、五份正式预测分片和两项独立真值评分均已完成。'+
    ('双侧达到正式性能门槛。' if joint else '双侧性能验收未通过。'),'',
    f'运行 {run}，代码 {commit}。'+pathlink('正式登记',regfile)+' · '+pathlink('预测冻结',rb/'prediction-state.json'),'',
    '## 源域选型和正式重训','',
    '选中 r2471 的仅后段恢复加直接末端增益。两侧分别运行原生强分支和辅助分支，先形成单独替换后段的复数波形，再用依据原两条分支算出的正实增益逐点相乘，保持后段波形的相位。两侧使用同一融合路径，分别拟合各自权重。LoRa 以 complex64 [B,8192] 输入和输出，WiSig 以 float32 [B,2,256] 输入和输出，I 通道在前。两个冻结识别器分别在恢复器外。','',
    '正式选择在目标访问前完成。相对源域完整强分支，直接增益版 Clean／六景／低城区净差为 LoRa 0／+21／+10，WiSig 0／+13／+6。相较换参考波形的重算版本，WiSig 低城区多修对净 2 包，源接收机索引 4 的退化较小。WiSig 六景区间跨零，源发射机索引 3 的低城区下降 2.7304 个百分点。按用户指定，选中该未做全量正式测试的同构方案进行复核。'+
    pathlink('直接增益源域报告',reports/'20261202-phase1-unified-practical-refinement-tail-source-s2026122471-r01/report.md')+' · '+
    pathlink('重算增益源域对照',reports/'20261202-phase1-unified-practical-recomputed-tail-source-s2026122481-r01/report.md'),'',
    '两侧分别使用原合法源 U 合同和固定种子重训 300 步。每侧 2,048 个物理包参与优化，512 个包留出。冻结原提案、仅后段模块、原恢复分支和识别器，只重训 1,297 个末端增益放行参数。两侧重训冻结后才开始正式预测。五个分片先执行真实权重无目标烟测，统一冻结预测后独立 CPU 评分。','',
    '## 正式七景','',
    'LoRa Full 为 15 台接收机，每台 2,000 包。WiSig Main 为 126,000 个 cross_rx 和 42,000 个 cross_both 包。配对差值以百分点计，六景计数为包次。','',
    '| 场景 | LoRa 候选／实增益 | 改对／改错 | 差值 | WiSig 候选／DURA v1.0 | 改对／改错 | 差值 |',
    '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for f,title in fields.items():
    cells=[title]
    for side in display:
        arena=current[side]['all_registered']['overall']
        ref=base_name[side]
        o=arena['paired'][ref][f]
        cells.extend([pct(accuracy(arena,'fusion',f))+'／'+pct(accuracy(arena,ref,f)),pair(o),pp(o['difference_pp'])])
    lines.append('| '+' | '.join(cells)+' |')
lines+=['']
for side,name in display.items():
    check=both[side]
    v=check['matches_main_reference']['six_scene']
    subset=current[side]['development_excluded']['overall']
    other='r17' if side=='wisig' else None
    anchor_note=''
    if other is not None:
        full=current[side]['all_registered']['overall']
        values='／'.join(pp(full['paired'][other][f]['difference_pp']) for f in key)
        anchor_note=f'对同包 R17 的 Clean／六景／低城区差值为 {values} 个百分点。'
    diffs='／'.join(pp(subset['paired'][base_name[side]][f]['difference_pp']) for f in key)
    prev='／'.join(pp(check['previous_cascade_diff_pp'][f]) for f in key)
    lines+=[f"{name} 相对{base_label[side]}的六景净差 {number(v['net'])} 次，95% 配对区间 {interval(check['practical_ci95_pp'])} 个百分点。与上一轮完整级联的同面板 Clean／六景／低城区准确率差值为 {prev} 个百分点。排除已登记开发样本后的 {number(subset['count'])} 包，相对主对照三项差值为 {diffs} 个百分点。"+anchor_note+pathlink(name+'独立评分',scores[side]),'']
lines+=['## 历史退化接收机','',
    '逐台差值以百分点计。右列给出同一合同的上一轮完整级联成绩。两轮均相对各自原对照。','',
    '| 数据集 | 正式接收机 | Clean | High | Mid | 低郊区 | 高城区 | 中城区 | 低城区 | 六景 | 低城区改对／改错 | 上轮六景／低城区 |',
    '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
for side,name in display.items():
    for rx_name, r in rx[side].items():
        nums=[pp(r[f]['difference_pp']) for f in fields]
        before=[pp(r[f]['previous_difference_pp']) for f in ('six_scene','practical_low_urban')]
        lines.append('| '+' | '.join([name,rx_name,*nums,pair(r['practical_low_urban']),'／'.join(before)])+' |')
lines+=['',pathlink('上一轮正式完整级联',reports/previous/'report.md'),'']
rx_names={key:name for group in priority.values() for name,key in group.items()}
for side,name in display.items():
    w=both[side]['worst']
    statements=[]
    for group, label in (('by_receiver','接收机'),('by_transmitter','发射机索引')):
        n, view, metrics = w[group]['key_metrics']
        n_detail, detail, result = w[group]['all_views']
        value=f'{label} {rx_names.get(n,n)} 在 {fields[view]} 的差值为 {pp(metrics["difference_pp"])} 个百分点'
        if (n,view)!=(n_detail,detail):
            value+=f'，逐景最小值为 {rx_names.get(n_detail,n_detail)} 的 {fields[detail]} {pp(result["difference_pp"])} 个百分点'
        statements.append(value+'。')
    lines+=[name+' 关键指标中退化最大的'+''.join(statements),'']
lines+=['## 训练与推理耗时','',
    '| 数据集 | 准备耗时 | 优化耗时 | 最大权重差 | 单包恢复 P50 | 单包恢复加识别 P50 |',
    '| --- | ---: | ---: | ---: | ---: | ---: |']
for side,name in display.items():
    p=profile[side]
    v=fit_info[side]
    lines+=[f'| {name} | {v["prepare_seconds"]:.2f} s | {v["optimize_seconds"]:.2f} s | {v["max_weight_diff"]:.8g} | {p["restoration"]["p50_ms"]:.2f} ms | {p["restored_recognition"]["p50_ms"]:.2f} ms |']
lines+=['',
    '训练复用同合同源 U 接收 IQ、分支波形和冻结教师结果。单包延迟用原生源 U 实包，在对应 N607 GPU 上以 FP32、关闭 TF32 测量。两套正式面板已经用于此前研发评估。'+
    pathlink('LoRa 重训记录',rb/'lora-fit.json')+' · '+pathlink('WiSig 重训记录',rb/'wisig-fit.json')+' · '+pathlink('核验汇总',dest),'']
report.write_text('\n'.join(lines),encoding='utf-8')
sys.path.insert(0,str(base/'tools'))
from experiment_registry import event
events = [json.loads(line)['status'] for line in (report.parent/'events.jsonl').read_text(encoding='utf-8').splitlines()]
if 'PREDICTIONS_COMPLETE' not in events:
    event(base,run,'PREDICTIONS_COMPLETE',[str(rb/'prediction-state.json'),str(rb/'lora-complete.json'),str(rb/'wisig-complete.json')],
          '两侧完整七景和五个分片独立核实已冻结。主预测矩阵分别位于运行根的 lora 和 wisig 子目录。')
if 'ANALYZED' not in events:
    event(base,run,'ANALYZED',[str(report),str(dest),*[str(x) for x in scores.values()]],
          'VERIFIED。两侧正式重训和七景独立 truth-last 均完成。'+('性能验收通过。' if joint else '性能验收未通过。'))
print(report)
print(json.dumps(dict(joint=joint,acceptance=both,
    priority={side:{name:{f:g[f]['difference_pp'] for f in key} for name,g in groups.items()} for side,groups in rx.items()}),
    ensure_ascii=False))
