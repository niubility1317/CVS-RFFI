import json
from pathlib import Path
import subprocess

local=Path('project:/local_artifacts/20261128-phase1-lora-wisig-observed-anchor-s2026113131-r01')
remote='n607-project:/runs/20261128-phase1-lora-wisig-observed-anchor-s2026113131-r01'
root=local/'readback'
report=Path('project:/automation_reports/CV-SincNet/20261128-phase1-lora-wisig-observed-anchor-s2026113131-r01')/'report.md'
folders={
    '':['scores.json','state.json','lora.log','wisig.log','score.log'],
    'lora':['complete.json','predictions.npz','smoke.json','timing.json'],
    'wisig':['complete.json','predictions.npz','frozen-smoke.json','timing.json'],
    'fit-lora':['fit.json','model.pt','smoke.json'],
    'fit-wisig':['fit.json','model.pt','smoke.json'],
}
modes={'direct':'直通','dura':'双阶段 DURA','real_gain':'独立实增益',
       'retained_observation':'实收分量约束','unconstrained_observation':'无分量约束'}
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
    numbers=['| 数据集与场景 | 直通 | 双阶段 DURA | 独立实增益 | 实收分量约束 | 无分量约束 |',
             '|---|---:|---:|---:|---:|---:|']
    pairs=['| 数据集 | 场景 | 实收分量约束相对 | 改对 | 改错 | 净变化 | 95% 配对区间 |',
           '|---|---|---|---:|---:|---:|---:|']
    resources=[]
    for key, name in (('lora','LoRa'),('wisig','WiSig')):
        fit=read(f'fit-{key}/fit.json')
        assert fit['status']=='SOURCE_FROZEN' and fit['steps']==6400 and fit['clean_calibration_ids']==1024 and fit['batch']==8
        assert fit['views_per_source_packet']==2 and set(fit['modes'])==set(tuple(modes)[3:])
        assert all(fit[k]==0 for k in ('F_reads','V_reads','TX_reads','target_reads'))
        assert read(f'fit-{key}/smoke.json')['status']=='PASS'
        assert read(f'{key}/complete.json')['status']=='PREDICTIONS_FROZEN'
        smoke='smoke.json' if key=='lora' else 'frozen-smoke.json'
        assert read(f'{key}/{smoke}')['status']=='PASS'
        results=evidence['results'][key]
        candidate=results['candidates']['retained_observation']
        other=results['candidates']['unconstrained_observation']
        assert sum(g['n'] for g in results['per_tx'].values())==160
        for view, label in views.items():
            row=candidate['correct'][view] | {'unconstrained_observation':other['correct'][view]['unconstrained_observation']}
            assert all(sum(g['correct'][view][method] for g in results['per_tx'].values())==value
                       for method,value in row.items())
            cells=' | '.join(f'{row[method]}/160（{100*row[method]/160:.2f}%）' for method in modes)
            numbers.append(f'| {name} {label} | {cells} |')
            contrasts=candidate['paired'] | {'unconstrained_observation':results['matched_ablation']}
            for method, pair in contrasts.items():
                stats=pair[view]
                net=stats['net']
                assert net==stats['repairs']-stats['harms']==row['retained_observation']-row[method]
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
                         f"实收分量约束纠正 {overlap['retained_observation'][fixed]} 包，无分量约束纠正 "
                         f"{overlap['unconstrained_observation'][fixed]} 包。")
        resources.append(f"- {name} 每条独立恢复路径 {fit['parameters']:,} 个参数，两臂合计用时 "
                         f"{fit['seconds']/60:.2f} 分钟，峰值已分配显存 {fit['peak_cuda_bytes']/2**30:.2f} GiB。"
                         f'原生 IQ 到恢复 IQ 的 B1 中位时延为 '
                         f"{times['retained_observation']['median_ms']:.2f} ms 和 {times['unconstrained_observation']['median_ms']:.2f} ms。")
    intro = ('LoRa 8,192 点和 WiSig 256 点继续共用逐频点实增益、复先验与两阶段 MAP 求解。'
             '两臂在各自合法源 U_s 从零训练，相同的相位对齐损失、同包增广和固定 6,400 步预算。'
             '候选在每个阶段保留至少 80% 的输入方向实投影，正交改动最多为输入 RMS 的 75%。'
             '两臂采用同一接收观测质量权重，分别用 512 个合法干净 U_s 拟合几何及校准门限。'
             '两个数据集沿用上一版已评分的固定 160 包源面板，仅依据盲物理 ID 复用。'
             '本轮训练未读取验证数据、目标或识别器。两套预测均冻结后由独立 CPU 接入源标签。')
    result='\n\n'.join(['## 独立评分与成本',intro.strip(),'\n'.join(numbers),'\n'.join(pairs),'\n'.join(resources)])
    tail=('逐 TX 正确数和全部对照的配对区间见独立评分。时延包括信道和不确定性估计、复先验、实增益与两阶段求解，'
          '冻结识别器的全链路耗时待正式验证。六景、全接收机及日期分组待对应 Full 测试。'
          f'\n\n[冻结权重、日志、逐 TX 与完整评分](project:/local_artifacts/20261128-phase1-lora-wisig-observed-anchor-s2026113131-r01/readback)\n')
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
