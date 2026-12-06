import datetime
import json
from pathlib import Path

root = Path('project:')
old_train = '20261129-phase1-shared-scratch-relaxed-s2026112967-r01'
new_train = '20261129-phase1-shared-distill-relaxed-s2026112979-r01'
retry = '20261129-phase1-shared-distill-relaxed-wisig-s2026112979-r02'
old_formal = '20261129-phase1-shared-scratch-relaxed-formal-s2026112967-r01'
new_formal = '20261129-phase1-shared-distill-relaxed-formal-s2026112979-r01'
old_score = '20261129-phase1-shared-scratch-relaxed-formal-score-s2026112967-r01'
new_score = '20261129-phase1-shared-distill-relaxed-formal-score-s2026112979-r01'
for old, new, module in ((old_formal, new_formal, 'shared_distilled_formal'),
                         (old_score, new_score, 'shared_distilled_score_dispatch')):
    spec = json.loads((root/'automation_reports/CV-SincNet'/old/'experiment.json').read_text(encoding='utf-8'))
    text = json.dumps(spec, ensure_ascii=False)
    for before, after in ((old_score, new_score), (old_formal, new_formal), (old_train, new_train),
                          ('2026112967', '2026112979'), ('2026112968', '2026112980'), ('2026112969', '2026112981'),
                          ('shared_scratch_relaxed_score_dispatch', 'shared_distilled_score_dispatch'),
                          ('shared_scratch_relaxed_formal', 'shared_distilled_formal')):
        text = text.replace(before, after)
    item = json.loads(text)
    item['code']['commit'] = 'b14c8033a0056fb943b62768b2b4d273e9cdf1a2'
    item['execution']['launch_command'] = item['execution']['launch_command'].replace(
        f'project:/local_artifacts/{new}/context.json',
        f'project:/local_artifacts/{old_train}/context.json')
    item['display_name'] = '双教师蒸馏恢复正式' + ('预测' if new == new_formal else '独立评分')
    item['description'] = '两侧源训练权重固定后七景预测，全部预测完成后独立真值评分。'
    item['data']['exposure'] = 'Historical LoRa Full, WiSig Main, previous target pilots and prior formal fusion scores exposed before this candidate was fixed.'
    item['parent_run_ids'] = ([new_train, retry, '20261129-phase1-shared-jointfailure-formal-s2026112957-r03']
                              if new == new_formal else [new_formal])
    item['checkpoint']['sources'] = [{'ref': new_train, 'role': 'LoRa candidate'},
                                     {'ref': retry, 'role': 'WiSig candidate, technical replacement'},
                                     {'ref': '20261129-phase1-shared-jointfailure-formal-s2026112957-r03', 'role': 'same-packet frozen controls'}]
    item['notes'] = ['Fixed full matrix and loss: docs/goals/SHARED_EXPERT_DISTILLATION_20261129.md.',
                     'Target results exposed before candidate definition; development evaluation.',
                     'WiSig source checkpoint comes from the import-order technical replacement.']
    for row in item['rows']:
        row['method'] = 'Source expert distilled shared physical real-gain restoration'
        row['config_ref'] = 'experiments/pamf_lora_main/' + module + '.py'
        row['data_overrides']['candidate'] = 'fixed source U expert-distilled scratch output'
    item['registered_at'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    (root/'local_artifacts'/new/'spec.json').write_text(json.dumps(item, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
