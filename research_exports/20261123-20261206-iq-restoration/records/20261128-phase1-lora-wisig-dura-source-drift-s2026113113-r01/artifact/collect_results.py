import json
from pathlib import Path
import subprocess

local=Path('project:/local_artifacts/20261128-phase1-lora-wisig-dura-source-drift-s2026113113-r01')
remote='n607-project:/runs/20261128-phase1-lora-wisig-dura-source-drift-s2026113113-r01'
root=local/'readback'
report=Path('project:/automation_reports/CV-SincNet/20261128-phase1-lora-wisig-dura-source-drift-s2026113113-r01')/'report.md'
folders={
    '':['scores.json','state.json','lora.log','wisig.log','score.log'],
    'lora':['complete.json','predictions.npz','smoke.json','timing.json'],
    'wisig':['complete.json','predictions.npz','frozen-smoke.json','timing.json'],
    'fit-lora':['fit.json','gates.pt','smoke.json'],
    'fit-wisig':['fit.json','gates.pt','smoke.json'],
}
modes={'direct':'直通','dura':'双阶段 DURA','real_gain':'独立实增益',
       'structured_nuisance':'时变相位与干扰','generic_nuisance':'原通用扰动'}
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
    numbers=['| 数据集与场景 | 直通 | 双阶段 DURA | 独立实增益 | 时变相位与干扰 | 原通用扰动 |',
             '|---|---:|---:|---:|---:|---:|']
    pairs=['| 数据集 | 场景 | 时变相位与干扰相对 | 改对 | 改错 | 净变化 | 95% 配对区间 |',
           '|---|---|---|---:|---:|---:|---:|']
    resources=[]
    for key, name in (('lora','LoRa'),('wisig','WiSig')):
        fit=read(f'fit-{key}/fit.json')
        assert fit['status']=='SOURCE_FROZEN' and fit['steps']==4800 and fit['batch']==8
        assert fit['views_per_source_packet']==2 and set(fit['arms'])==set(tuple(modes)[3:])
        assert all(fit[k]==0 for k in ('F_reads','V_reads','TX_reads','target_reads'))
        assert read(f'fit-{key}/smoke.json')['status']=='PASS'
        assert read(f'{key}/complete.json')['status']=='PREDICTIONS_FROZEN'
        smoke='smoke.json' if key=='lora' else 'frozen-smoke.json'
        assert read(f'{key}/{smoke}')['status']=='PASS'
        results=evidence['results'][key]
        candidate=results['candidates']['structured_nuisance']
        other=results['candidates']['generic_nuisance']
        assert sum(g['n'] for g in results['per_tx'].values())==160
        for view, label in views.items():
            row=candidate['correct'][view] | {'generic_nuisance':other['correct'][view]['generic_nuisance']}
            assert all(sum(g['correct'][view][method] for g in results['per_tx'].values())==value
                       for method,value in row.items())
            cells=' | '.join(f'{row[method]}/160（{100*row[method]/160:.2f}%）' for method in modes)
            numbers.append(f'| {name} {label} | {cells} |')
            contrasts=candidate['paired'] | {'generic_nuisance':results['matched_ablation']}
            for method, pair in contrasts.items():
                stats=pair[view]
                net=stats['net']
                assert net==stats['repairs']-stats['harms']==row['structured_nuisance']-row[method]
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
                         f"时变相位与干扰纠正 {overlap['structured_nuisance'][fixed]} 包，原通用扰动纠正 "
                         f"{overlap['generic_nuisance'][fixed]} 包。")
        resources.append(f"- {name} 每条融合支路 {fit['parameters']:,} 个新增参数，两臂合计用时 "
                         f"{fit['seconds']/60:.2f} 分钟，峰值已分配显存 {fit['peak_cuda_bytes']/2**30:.2f} GiB。"
                         f'固定上下文后的两阶段 B1 中位时延为 '
                         f"{times['structured_nuisance']['median_ms']:.2f} ms 和 {times['generic_nuisance']['median_ms']:.2f} ms。")
    intro=('两套数据使用完全相同的增量 DURA 结构和通用扰动代码。冻结参考按本域登记，LoRa 为原生实增益，WiSig 为原 R69。'
           '两臂相同随机初始化、合法源 IQ 抽样、基础模拟、优化器、32,685 参数及 4,800 步预算。'
           '每步取 8 个物理包，各模拟两次。候选在共同基础扰动上用独立随机流叠加包内相位轨迹和部分跨块相关干扰。'
           '基础模拟中逐点相同的 Clean 配对保持原样。两臂训练损失相同，均只在推理时应用同一 3088 号方差映射及新增改动 RMS 上限。'
           'LoRa 合法源训练 25,198 包，WiSig 52,604 包，无识别器、TX 标签、V 或目标拟合访问。\n\n'
           'LoRa b200_1 和 WiSig RX8 各 160 个新源 V 物理包，排除九轮先前面板。'
           'WiSig 源 V 母集存在历史曝光。两个数据集均先冻结全部预测，再由独立 CPU 接入真值。\n\n')
    result='\n\n'.join(['## 独立评分与成本',intro.strip(),'\n'.join(numbers),'\n'.join(pairs),'\n'.join(resources)])
    tail=('逐 TX 正确数和全部对照的配对区间见独立评分。时延仅计两个恢复阶段和求解，'
          '冻结专家、上下文与识别器的全链路耗时待正式验证。六景、全接收机及日期分组待对应 Full 测试。'
          f'\n\n[冻结权重、日志、逐 TX 与完整评分](project:/local_artifacts/20261128-phase1-lora-wisig-dura-source-drift-s2026113113-r01/readback)\n')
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
