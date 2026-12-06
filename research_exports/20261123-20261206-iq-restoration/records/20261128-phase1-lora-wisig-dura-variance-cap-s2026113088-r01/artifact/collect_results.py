import json
from pathlib import Path
import subprocess

root=Path('project:/local_artifacts/20261128-phase1-lora-wisig-dura-variance-cap-s2026113088-r01')/'readback'
remote='n607-project:/runs/20261128-phase1-lora-wisig-dura-variance-cap-s2026113088-r01'
report=Path('project:/automation_reports/CV-SincNet/20261128-phase1-lora-wisig-dura-variance-cap-s2026113088-r01')/'report.md'

artifacts={'':['scores.json','state.json','score.log','lora.log','wisig.log']}
for dataset in ('lora','wisig'):
    artifacts['fit-'+dataset]=['calibration.json']
    artifacts[dataset]=['complete.json','timing.json','predictions.npz',
                        'smoke.json' if dataset=='lora' else 'frozen-smoke.json']
for folder, names in artifacts.items():
    target=root/folder
    target.mkdir(exist_ok=True,parents=True)
    path=remote+('/'+folder if folder else '')
    subprocess.run(['scp','-F','project:/tools/n607_ssh_config','-o','BatchMode=yes','-o','ConnectTimeout=8',
                    *(f'N607:{path}/{name}' for name in names),str(target)],check=True)


def load(file):
    return json.loads((root/file).read_text(encoding='utf-8'))


score=load('scores.json')
assert load('state.json')['status']=='ANALYZED' and score['truth_last'] and score['target_reads']==0
assert score['n_per_view']==160
names={'direct':'直通','dura':'双阶段 DURA','real_gain':'独立实增益','variance_capped':'方差限幅','same_unbounded':'同权重无约束'}
scenes={'clean':'Clean','practical_low_urban':'低城区'}
summary=['| 数据集与场景 | '+' | '.join(names.values())+' |','|---|'+('---:|'*len(names))]
comp=['| 数据集 | 场景 | 方差限幅相对 | 改对 | 改错 | 净变化 | 95% 配对区间 |','|---|---|---|---:|---:|---:|---:|']
compute=[]
for d, display in (('lora','LoRa'),('wisig','WiSig')):
    result=score['results'][d]
    candidate=result['candidates']['variance_capped']
    baseline=result['candidates']['same_unbounded']
    proof=load(f'fit-{d}/calibration.json')
    assert (proof['status'],proof['dataset'],proof['packets'],proof['learned_parameters'])==('SOURCE_FROZEN',d,512,0)
    assert not any(proof[k] for k in ('F_reads','V_reads','TX_reads','target_reads'))
    assert load(f'{d}/complete.json')['status']=='PREDICTIONS_FROZEN'
    smoke='smoke.json' if d=='lora' else 'frozen-smoke.json'
    assert load(f'{d}/{smoke}')['status']=='PASS'
    assert sum(g['n'] for g in result['per_tx'].values())==160
    for scene, short in scenes.items():
        counts=candidate['correct'][scene] | {'same_unbounded':baseline['correct'][scene]['same_unbounded']}
        assert all(sum(g['correct'][scene][m] for g in result['per_tx'].values())==v for m,v in counts.items())
        summary.append(f'| {display} {short} | '+' | '.join(f'{counts[m]}/160（{100*counts[m]/160:.2f}%）' for m in names)+' |')
        for method, pair in (candidate['paired'] | {'same_unbounded':result['matched_ablation']}).items():
            z=pair[scene]
            assert z['net']==z['repairs']-z['harms']==counts['variance_capped']-counts[method]
            lo,hi=z['ci95']
            comp.append(f"| {display} | {short} | {names[method]} | {z['repairs']} | {z['harms']} | {z['net']:+d} | [{lo:+.1f}, {hi:+.1f}] |")
    c=proof['calibration']
    cost=load(f'{d}/timing.json')['timings']
    decision='通过' if candidate['promote'] else '未通过'
    clean='通过' if candidate['clean_pass'] else '未通过'
    compute.append(f"- {display} 晋级{decision}，Clean 保持{clean}。相对方差对数的冻结端点为 "
                   f"{c['lower_logvar']:.3f} 和 {c['upper_logvar']:.3f}，最大 RMS 改动半径为实收的 "
                   f"{c['max_radius']:.3f} 倍。源模拟强扰动有效包 {c['strong_samples']}/512。")
    compute.append(f"- {display} 校准用时 {proof['elapsed_seconds']:.2f} s，峰值已分配显存 "
                   f"{proof['peak_cuda_bytes']/2**30:.2f} GiB。两阶段加输出约束的 B1 中位耗时 "
                   f"{cost['variance_capped']['median_ms']:.2f} ms，同权重无约束为 {cost['same_unbounded']['median_ms']:.2f} ms。")
intro=('统一读出从归档 DURA 接收端估计方差和实收包 RMS 构造相对方差，再对完整输出的改动限幅。'
       '每个数据集用 512 个合法源 U_s Clean 包和独立通用模拟配对预先冻结同一量化公式的参数。'
       '运行期间未读取识别器、TX 标签、V 或目标数据以拟合映射。低于 Clean 上端分位时样本原样通过。'
       '候选和无约束对照使用同一冻结复数支路及恢复结果，本轮新增训练参数和更新均为零。'
       '\n\nLoRa b200_1、WiSig 物理 RX6 各固定 160 个新源 V 物理包，Clean 与低城区同包。'
       '逐物理 ID 排除六个旧面板。WiSig 母集中包含历史已曝光的源 V 包。'
       '两套所有预测固定后独立 CPU 接入源 V 真值。')
out='\n\n'.join(('## 独立评分与校准成本',intro,'\n'.join(summary),'\n'.join(comp),'\n'.join(compute)))
text=report.read_text(encoding='utf-8')
assert '## 独立评分与校准成本' not in text
text=text.split('## 结果与覆盖')[0].rstrip().replace('当前登记状态：PLANNED（实际状态按events.jsonl及独立证据更新）',
                                                   '当前登记状态：ANALYZED（源域筛查完成）')
tail=('逐 TX 和独立配对评分见记录。时延不含冻结专家前向和分类器。完整七场景、全接收机和日期分组待对应正式矩阵。'
      f'\n\n[冻结校准、日志及独立评分](project:/local_artifacts/20261128-phase1-lora-wisig-dura-variance-cap-s2026113088-r01/readback)\n')
report.write_text(text+'\n\n'+out+'\n\n'+tail,encoding='utf-8')
print(out)
