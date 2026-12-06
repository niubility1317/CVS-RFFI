import json
from pathlib import Path
import subprocess

local=Path('project:/local_artifacts/20261128-phase1-lora-wisig-shared-gain-dura-s2026113121-r01')
remote='n607-project:/runs/20261128-phase1-lora-wisig-shared-gain-dura-s2026113121-r01'
root=local/'readback'
report=Path('project:/automation_reports/CV-SincNet/20261128-phase1-lora-wisig-shared-gain-dura-s2026113121-r01')/'report.md'
folders={
    '':['scores.json','state.json','lora.log','wisig.log','score.log'],
    'lora':['complete.json','predictions.npz','smoke.json','timing.json'],
    'wisig':['complete.json','predictions.npz','frozen-smoke.json','timing.json'],
    'fit-lora':['fit.json','model.pt','smoke.json'],
    'fit-wisig':['fit.json','model.pt','smoke.json'],
}
modes={'direct':'直通','dura':'双阶段 DURA','real_gain':'独立实增益',
       'shared_frequency_gain':'逐频点实增益','shared_packet_gain':'包均值实增益'}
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
    numbers=['| 数据集与场景 | 直通 | 双阶段 DURA | 独立实增益 | 逐频点实增益 | 包均值实增益 |',
             '|---|---:|---:|---:|---:|---:|']
    pairs=['| 数据集 | 场景 | 逐频点实增益相对 | 改对 | 改错 | 净变化 | 95% 配对区间 |',
           '|---|---|---|---:|---:|---:|---:|']
    resources=[]
    for key, name in (('lora','LoRa'),('wisig','WiSig')):
        fit=read(f'fit-{key}/fit.json')
        assert fit['status']=='SOURCE_FROZEN' and fit['steps']==6400 and fit['clean_calibration_ids']==512 and fit['batch']==8
        assert fit['views_per_source_packet']==2 and set(fit['modes'])==set(tuple(modes)[3:])
        assert all(fit[k]==0 for k in ('F_reads','V_reads','TX_reads','target_reads'))
        assert read(f'fit-{key}/smoke.json')['status']=='PASS'
        assert read(f'{key}/complete.json')['status']=='PREDICTIONS_FROZEN'
        smoke='smoke.json' if key=='lora' else 'frozen-smoke.json'
        assert read(f'{key}/{smoke}')['status']=='PASS'
        results=evidence['results'][key]
        candidate=results['candidates']['shared_frequency_gain']
        other=results['candidates']['shared_packet_gain']
        assert sum(g['n'] for g in results['per_tx'].values())==160
        for view, label in views.items():
            row=candidate['correct'][view] | {'shared_packet_gain':other['correct'][view]['shared_packet_gain']}
            assert all(sum(g['correct'][view][method] for g in results['per_tx'].values())==value
                       for method,value in row.items())
            cells=' | '.join(f'{row[method]}/160（{100*row[method]/160:.2f}%）' for method in modes)
            numbers.append(f'| {name} {label} | {cells} |')
            contrasts=candidate['paired'] | {'shared_packet_gain':results['matched_ablation']}
            for method, pair in contrasts.items():
                stats=pair[view]
                net=stats['net']
                assert net==stats['repairs']-stats['harms']==row['shared_frequency_gain']-row[method]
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
                         f"逐频点实增益纠正 {overlap['shared_frequency_gain'][fixed]} 包，包均值实增益纠正 "
                         f"{overlap['shared_packet_gain'][fixed]} 包。")
        resources.append(f"- {name} 每条独立恢复路径 {fit['parameters']:,} 个参数，两臂合计用时 "
                         f"{fit['seconds']/60:.2f} 分钟，峰值已分配显存 {fit['peak_cuda_bytes']/2**30:.2f} GiB。"
                         f'原生 IQ 到恢复 IQ 的 B1 中位时延为 '
                         f"{times['shared_frequency_gain']['median_ms']:.2f} ms 和 {times['shared_packet_gain']['median_ms']:.2f} ms。")
    intro = ('LoRa 8,192 点和 WiSig 256 点共用从原生 IQ 估计信道、逐频点实增益、可学习先验和两阶段展开的完整代码。'
             '两数据集分别从零训练。在各自已登记的合法 U_s 训练，隐藏 TX 真值。保留 512 个独立 U_s 包校准 Clean 门限，'
             '阈值均取 Clean 质量分数的 99.5% 分位。既有 DURA 和实增益只参与冻结对照。'
             '匹配控制把逐频点增益替换为包平均值，两臂初始化、数据、训练目标、步数和推理规则均相同。'
             'LoRa b200_mini_1 及 WiSig RX3 各用同一模式共享的 160 包。WiSig 的 40 包未进入两轮 RX3 专项筛查，'
             '120 包按固定种子补齐。全部 WiSig 包曾纳入早期 1,800 包评估。只有在两数据集所有预测均固定后，CPU 评分器才打开源域真值。')
    result='\n\n'.join(['## 独立评分与成本',intro.strip(),'\n'.join(numbers),'\n'.join(pairs),'\n'.join(resources)])
    tail=('逐 TX 正确数和全部对照的配对区间见独立评分。时延包括信道和不确定性估计、复先验、实增益与两阶段求解，'
          '冻结识别器的全链路耗时待正式验证。六景、全接收机及日期分组待对应 Full 测试。'
          f'\n\n[冻结权重、日志、逐 TX 与完整评分](project:/local_artifacts/20261128-phase1-lora-wisig-shared-gain-dura-s2026113121-r01/readback)\n')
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
