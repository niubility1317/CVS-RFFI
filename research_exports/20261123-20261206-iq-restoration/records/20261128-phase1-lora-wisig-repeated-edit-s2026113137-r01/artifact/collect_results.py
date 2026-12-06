import json
from pathlib import Path
import subprocess

local=Path('project:/local_artifacts/20261128-phase1-lora-wisig-repeated-edit-s2026113137-r01')
remote='n607-project:/runs/20261128-phase1-lora-wisig-repeated-edit-s2026113137-r01'
root=local/'readback'
report=Path('project:/automation_reports/CV-SincNet/20261128-phase1-lora-wisig-repeated-edit-s2026113137-r01')/'report.md'
folders={
    '':['scores.json','state.json','lora.log','wisig.log','score.log'],
    'lora':['complete.json','predictions.npz','smoke.json','timing.json'],
    'wisig':['complete.json','predictions.npz','frozen-smoke.json','timing.json'],
}
modes={'direct':'直通','dura':'双阶段 DURA','real_gain':'独立实增益',
       'preamble_common_edit':'前导相干修改','energy_matched_edit':'同能量未投影修改'}
views={'clean':'Clean','practical_low_urban':'低城区'}


def read(path):
    return json.loads((root/path).read_text(encoding='utf-8'))


def pull():
    for folder, files in folders.items():
        target=root/folder
        target.mkdir(parents=True,exist_ok=True)
        remote_folder=remote+('/'+folder if folder else '')
        command=['scp','-F','project:/tools/n607_ssh_config','-o','BatchMode=yes','-o','ConnectTimeout=8']
        subprocess.run([*command,*(f'N607:{remote_folder}/{name}' for name in files),str(target)],check=True)


def summarize():
    evidence=read('scores.json')
    assert read('state.json')['status']=='ANALYZED'
    assert evidence['truth_last'] and evidence['target_reads']==0 and evidence['n_per_view']==160
    numbers=['| 数据集与场景 | 直通 | 双阶段 DURA | 独立实增益 | 前导相干修改 | 同能量未投影修改 |',
             '|---|---:|---:|---:|---:|---:|']
    pairs=['| 数据集 | 场景 | 前导相干修改相对 | 改对 | 改错 | 净变化 | 95% 配对区间 |',
           '|---|---|---|---:|---:|---:|---:|']
    resources=[]
    for key, name in (('lora','LoRa'),('wisig','WiSig')):
        fit=json.loads((local.parent/'20261128-phase1-lora-wisig-observed-anchor-s2026113131-r01'/f'readback/fit-{key}/fit.json').read_text(encoding='utf-8'))
        assert fit['status']=='SOURCE_FROZEN' and fit['steps']==6400 and fit['clean_calibration_ids']==1024 and fit['batch']==8
        assert fit['views_per_source_packet']==2 and 'retained_observation' in fit['modes']
        assert all(fit[k]==0 for k in ('F_reads','V_reads','TX_reads','target_reads'))
        assert read(f'{key}/complete.json')['status']=='PREDICTIONS_FROZEN'
        smoke='smoke.json' if key=='lora' else 'frozen-smoke.json'
        assert read(f'{key}/{smoke}')['status']=='PASS'
        results=evidence['results'][key]
        candidate=results['candidates']['preamble_common_edit']
        other=results['candidates']['energy_matched_edit']
        assert sum(g['n'] for g in results['per_tx'].values())==160
        for view, label in views.items():
            row=candidate['correct'][view] | {'energy_matched_edit':other['correct'][view]['energy_matched_edit']}
            assert all(sum(g['correct'][view][method] for g in results['per_tx'].values())==value
                       for method,value in row.items())
            cells=' | '.join(f'{row[method]}/160（{100*row[method]/160:.2f}%）' for method in modes)
            numbers.append(f'| {name} {label} | {cells} |')
            contrasts=candidate['paired'] | {'energy_matched_edit':results['matched_ablation']}
            for method, pair in contrasts.items():
                stats=pair[view]
                net=stats['net']
                assert net==stats['repairs']-stats['harms']==row['preamble_common_edit']-row[method]
                lo,hi=stats['ci95']
                pairs.append(f"| {name} | {label} | {modes[method]} | {stats['repairs']} | {stats['harms']} | "
                             f"{net:+} | [{lo:+.1f}, {hi:+.1f}] |")
        fixed='practical_low_urban'
        overlap=results['corrected_when_both_wrong']
        nn=results['both_experts_wrong'][fixed]
        decision='通过' if candidate['promote'] else '未通过'
        clean='通过' if candidate['clean_pass'] else '未通过'
        times=read(f'{key}/timing.json')['timings']
        resources.append(f"- {name} 晋级{decision}，Clean 保持{clean}。两旧恢复器都判错的 {nn} 包中，"
                         f"前导相干修改纠正 {overlap['preamble_common_edit'][fixed]} 包，同能量未投影修改纠正 "
                         f"{overlap['energy_matched_edit'][fixed]} 包。")
        resources.append(f"- {name} 两条路径同用 {fit['parameters']:,} 个已冻结参数，"
                         "本轮新增参数和训练步数均为 0。"
                         f"原生 IQ 到相干修改读出的 B1 中位时延 {times['preamble_common_edit']['median_ms']:.2f} ms。")
    intro = ('两套数据共用重复前导投影算法和同能量消融。LoRa 8 条 1,024 点 chirp，WiSig 窗口内 4 个 20 点 L-STF 周期。'
             '两条路径复用 s3131 同域冻结权重和门控。逐包对齐重复间相对相位后，候选仅保留按频点可靠性加权的相干改动。'
             '匹配对照保留原修改方向，逐包核对两臂改动 RMS 和支持窗口。幅度上限为编辑区间输入 RMS 的 25%。'
             '每套数据按原顺序复用 160 个已曝光源域开发包，预测双冻结后独立评分。')
    result='\n\n'.join(['## 独立评分与成本',intro.strip(),'\n'.join(numbers),'\n'.join(pairs),'\n'.join(resources)])
    tail=('逐 TX 正确数和全部对照的配对区间见独立评分。时延包括信道和不确定性估计、复先验、实增益与两阶段求解，'
          '冻结识别器的全链路耗时待正式验证。六景、全接收机及日期分组待对应 Full 测试。'
          f'\n\n[冻结权重、日志、逐 TX 与完整评分](project:/local_artifacts/20261128-phase1-lora-wisig-repeated-edit-s2026113137-r01/readback)\n')
    text=report.read_text(encoding='utf-8')
    if '## 独立评分与成本' in text:
        raise ValueError('Results already appended')
    text=text.split('## 结果与覆盖')[0].rstrip().replace('当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）',
                                                       '当前登记状态：ANALYZED（源域筛查完成）')
    report.write_text(text+'\n\n'+result+'\n\n'+tail,encoding='utf-8')
    print(result)


if __name__=='__main__':
    pull()
    summarize()
